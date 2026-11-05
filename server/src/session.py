"""Per-connection session state.

One :class:`Session` per WebSocket, owning **both** sources. Keeping them together is what
makes echo suppression possible at all (it needs to correlate the two channels) and avoids a
cross-connection session registry with join races and TTL reaping.

Concurrency shape:

* the WebSocket receive loop only ever calls :meth:`on_audio`, which is synchronous and cheap;
* one worker task per source drains that source's pending utterances in order;
* at most one *ask* in flight, spawned by :meth:`on_ask` and cancelled by the next ask. It is
  an orchestrator: it owns a child task per provider stream -- the fast pre-answer and the
  answer proper -- and only decides and sends, never streams. A new ask cancels all three;
* everything outbound goes onto :attr:`out`, drained by a single writer task in the route,
  because Starlette's ``WebSocket`` is not safe for concurrent sends.

The session holds no transcript *itself*, and that part has not changed -- a ``Session`` dies
with its socket, so anything kept here would be wiped by the reconnect it is most needed
across. What changed is that there is now somewhere else to put it: a :class:`SessionRecorder`,
owned by the route rather than by this object, keyed by the ``session_id`` from the hello --
which the client mints once per process and re-sends on every reconnect. So the server
accumulates the interview across connections, and an ``ask`` no longer has to carry one.

The client still sends its transcript when the server has no store, and the server still
prefers one over refusing an ask, so both arrangements work. ``ready`` says which is in force,
as ``transcript_owner``.

Six places talk to the recorder, and each is placed rather than convenient:

* :meth:`_transcribe_final` appends the turn immediately *after* sending the final, so stored
  order is wire order and a slow store never delays the text;
* :meth:`_caption_feed` retains the live caption, in memory, because at ask time the question
  often exists only as one;
* :meth:`_enqueue` and :meth:`_transcribe_final` record what the pipeline discards;
* :meth:`_run_ask` resolves the transcript, under a timeout it cannot exceed, and records the
  finished ask and both its stages.

Every one of those is wrapped. A store is an enhancement, like captions and answers, and the
thing it must never do is break a live interview -- so none of them can raise into the audio
path, and :meth:`_resolve_transcript` can neither raise nor hang, because it sits in front of
the exactly-one-``answer_end`` invariant.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections import deque
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

import numpy as np

from answers import (
    MAX_QUESTION_CHARS,
    SCREEN_READ_MAX_TOKENS,
    AnswerEngine,
    AnswerError,
    ScreenEngine,
    compose_system_prompt,
    interviewer_lines,
    recent_transcript,
    screen_scale,
    screen_text,
    take_quick_verdict,
    too_large_numbers,
    user_turn,
)
from audio_health import SLOW_RATIO, AudioClock
from captions import CaptionEngine, CaptionStream
from config import LlmSettings, Settings
from contracts import SCREEN_SEVERAL_NOTE, SCREEN_UNREAD_NOTE, quick_note
from echo import EchoGate, EchoSuppressor, EnergyTrack, EnvelopeMatch, envelope_correlation
from filters import HallucinationFilter, normalize_text
from meeting_protocol import (
    MAX_SCREEN_IMAGES,
    SAMPLE_RATE,
    SOURCE_MIC,
    SOURCE_NAMES,
    SOURCE_SPEAKER,
)
from runtime import LlmRuntime, LlmRuntimeHolder
from segmenter import Utterance, VadSegmenter
from store.persistence import NULL_RECORDER, SessionRecorder
from store.records import AskRecord, DiscardRecord, ResolvedTranscript, StageRecord
from transcriber import Transcriber, pcm_to_float32

logger = logging.getLogger(__name__)

OUT_QUEUE_SIZE = 256
#: Audio frames that may wait for the caption decoder (~2s at 20ms frames).
CAPTION_QUEUE_FRAMES = 100
_WATCHDOG_INTERVAL = 0.5
#: How often the mic is checked for echo while nobody is necessarily talking into it, and over
#: how much audio. See `Session._watch_for_echo`.
_ECHO_WATCH_EVERY = SAMPLE_RATE // 2
_ECHO_WATCH_WINDOW = 3 * SAMPLE_RATE

#: The screenshot formats an ask may come with, as data-URL prefixes.
_SCREEN_IMAGE_PREFIXES = ("data:image/jpeg;base64,", "data:image/png;base64,")
#: Longest screenshot accepted, in data-URL characters: about 6 MB of image. The client sends a
#: JPEG of a few hundred kilobytes; this only stops something absurd reaching a provider.
MAX_SCREEN_IMAGE_CHARS = 8_000_000


def screen_image_problem(image: object) -> str | None:
    """Why ``image`` cannot be sent to the vision model, or None when it can."""
    if not isinstance(image, str):
        return "image must be a string"
    if not image.startswith(_SCREEN_IMAGE_PREFIXES):
        return "image must be a base64 JPEG or PNG data URL"
    if len(image) > MAX_SCREEN_IMAGE_CHARS:
        return f"image is larger than {MAX_SCREEN_IMAGE_CHARS} characters"
    return None


def screen_images(msg: dict) -> tuple[list[str], list[str]]:
    """The screenshots a ``screen`` message carries, in order, and why any were dropped.

    ``images`` (several) wins over ``image`` (one). Bad ones are dropped one by one rather than
    costing the rest, and past MAX_SCREEN_IMAGES the newest are dropped.
    """
    raw = msg.get("images")
    if raw is None:
        raw = [] if msg.get("image") is None else [msg.get("image")]
    elif not isinstance(raw, list):
        return [], ["images must be a list"]
    images: list[str] = []
    problems: list[str] = []
    for number, image in enumerate(raw, start=1):
        problem = screen_image_problem(image)
        if problem is not None:
            problems.append(f"screenshot {number}: {problem}")
        elif len(images) >= MAX_SCREEN_IMAGES:
            problems.append(f"screenshot {number}: more than {MAX_SCREEN_IMAGES} screenshots")
        else:
            images.append(image)
    return images, problems


def _filter_detail(result) -> dict:
    """The whisper metrics behind a filtered-out utterance.

    These are computed on every final, consulted by ``HallucinationFilter`` and then thrown
    away -- they never reach the client and have never been stored. Recording them next to the
    text they rejected is what makes the three thresholds in ``filters.py`` tunable against
    real meetings rather than by feel. Worst segment only: that is the one the filter judged.
    """
    if not result.segments:
        return {}
    worst = max(result.segments, key=lambda s: s.no_speech_prob)
    return {
        "no_speech_prob": round(worst.no_speech_prob, 4),
        "avg_logprob": round(worst.avg_logprob, 4),
        "compression_ratio": round(worst.compression_ratio, 4),
        "segments": len(result.segments),
    }


@dataclass(slots=True)
class CaptionJob:
    """Either a frame of audio for the decoder, or a cut between caption segments."""

    audio: np.ndarray | None
    speaking: bool
    #: Sample index just past this frame. Unused on a cut.
    at_sample: int
    #: The segmenter is inside an utterance after this frame. Mic captions show only then:
    #: the decoder writes words for room noise and for the meeting audio coming back through
    #: the speakers, and neither is you talking.
    voice: bool = True
    #: On a cut: the utterance was dropped (too short, or no voice in it), so no final will
    #: replace its caption -- take it off the screen now.
    clear: bool = False


@dataclass(slots=True)
class _QuickStage:
    """The pre-answer stage of one ask, shared between the orchestrator and its child."""

    task: asyncio.Task | None = None
    #: Characters actually sent to the client. Deliberately *not* added to the answer's own
    #: `produced`, which stays the answer's output so `reason: "empty"` keeps meaning what it
    #: says: the answer proper said nothing. A bridge on screen does not make that a success.
    #:
    #: It is also what makes the verdict believable -- a stage that claimed to be a complete
    #: answer and emitted nothing is not one. See Session._bridge_was_enough.
    produced: int = 0
    #: Characters *received* from the provider, including the few still held back while the
    #: verdict line is parsed. A separate count from `produced` because the two answer
    #: different questions: this one is "has this stage started speaking?", which is what
    #: decides whether cutting it short would interrupt it (see Session._settle_quick), while
    #: `produced` is "did it actually say anything?", which is what makes a verdict credible.
    #: Conflating them would cancel a bridge whose first chunk was still inside the parser.
    received: int = 0
    #: The first line's verdict: True for COMPLETE, False for MORE, None when the model never
    #: said -- or when there is no pre-answer stage at all, which is why None is the value that
    #: means "run the answer proper".
    verdict: bool | None = None
    #: The provider's own finish_reason, so a bridge cut off at the token cap cannot claim to
    #: be a finished answer.
    finish_reason: str | None = None
    #: Set only on the one path where the stream ran to its end without raising. A bridge that
    #: died mid-sentence stops mid-sentence, whatever its first line promised.
    clean: bool = False
    #: Everything this stage sent, accumulated for the record only -- the deltas themselves are
    #: already gone down the socket. Appended to only when something is recording, so a server
    #: with no store allocates nothing here.
    text: list[str] = field(default_factory=list)
    #: Timings. `first_token` is the number every latency claim in config.py and the README
    #: rests on, and until now it has only ever been measured by hand.
    started_at: datetime | None = None
    first_token_at: datetime | None = None
    ended_at: datetime | None = None
    #: What was actually asked for, so the record names the model that wrote the text rather
    #: than the one configured now.
    model: str | None = None
    #: Which of the provider's keys answered (see keypool.py), for the record.
    key_fingerprint: str | None = None
    #: Why this stage failed, for the record only: a bridge's errors are never sent.
    error_code: str | None = None
    error_message: str | None = None


@dataclass(frozen=True, slots=True)
class _AnswerRoute:
    """Which engines write one ask's answer proper, and its fallback."""

    engine: AnswerEngine
    provider: str
    fallback: AnswerEngine | None
    fallback_provider: str | None
    #: True for a screen ask, whichever engine writes it: it is answered under
    #: `screen_answer_output_contract` rather than `answer_output_contract`.
    from_screen: bool = False


@dataclass(frozen=True, slots=True)
class PromptContracts:
    """A user's own output contracts for one session, in place of the server's.

    From the prompt set a Pro or Max account started the session with (``routes/stream.py``).
    ``answer`` replaces ``answer_output_contract`` and ``quick`` replaces
    ``answer_quick_output_contract``. A screen ask's answer proper keeps the server's
    ``screen_answer_output_contract``: a set has no screen prompt of its own.
    """

    answer: str
    quick: str


#: The fallback's request size a provider has accepted, learned from its "too large" refusals:
#: engine description -> characters. Module-wide because the engine outlives any one session,
#: and a refusal one session ran into is one the next should not.
_FALLBACK_FITS: dict[str, int] = {}

#: Share of a refusal's stated limit to aim for: the refusal counts tokens and this counts
#: characters, so the conversion is an estimate, and the answer needs room within the minute.
_FIT_MARGIN = 0.8


def _request_chars(prompt: str, transcript: str, question, screen, note) -> int:
    return len(prompt) + len(user_turn(transcript, question, screen, note))


def _trim_to(prompt: str, transcript: str, max_chars: int, question, screen, note) -> str | None:
    """``transcript`` trimmed so the whole request is at most ``max_chars``, or ``None`` when
    even an empty one would not fit."""
    room = max_chars - _request_chars(prompt, "", question, screen, note)
    if room <= 0:
        return None
    # `recent_transcript` keeps whole turns, newest first; a limit of 0 would mean "all".
    return recent_transcript(transcript, max_chars=room)


def _fallback_transcript(
    engine: AnswerEngine, settings, prompt: str, transcript: str, question, screen, note
) -> str:
    """The transcript the fallback is sent: trimmed to its request budget, when it has one."""
    budgets = [b for b in (settings.answer_fallback_max_request_chars,) if b > 0]
    if (learned := _FALLBACK_FITS.get(engine.description)) is not None:
        budgets.append(learned)
    if not budgets:
        return transcript
    trimmed = _trim_to(prompt, transcript, min(budgets), question, screen, note)
    # Nothing left after the system prompt: send the last turn or so anyway, and let the
    # provider say whether it fits.
    return trimmed if trimmed is not None else recent_transcript(transcript, max_chars=2000)


def _refit(
    engine: AnswerEngine, exc: BaseException, prompt: str, transcript: str, question, screen, note
) -> str | None:
    """After a "too large" refusal that says by how much: a transcript that should fit, and
    that size remembered for the next ask. ``None`` when there is nothing to trim to."""
    if not isinstance(exc, AnswerError) or exc.code != "answer_too_large":
        return None
    numbers = too_large_numbers(str(exc))
    if numbers is None:
        return None
    limit, requested = numbers
    sent = _request_chars(prompt, transcript, question, screen, note)
    fits = int(sent * limit / requested * _FIT_MARGIN)
    _FALLBACK_FITS[engine.description] = min(fits, _FALLBACK_FITS.get(engine.description, fits))
    logger.info(
        "%s refused %d tokens (limit %d); fallback requests kept to %d characters",
        engine.description,
        requested,
        limit,
        _FALLBACK_FITS[engine.description],
    )
    trimmed = _trim_to(prompt, transcript, fits, question, screen, note)
    return trimmed if trimmed is not None and len(trimmed) < len(transcript) else None


def _answer_route(
    run: LlmRuntime, *, from_screen: bool, answer_fallback: bool = True
) -> _AnswerRoute:
    """The engines for one ask.

    A screen ask (one that announced a screenshot) is written by the screen-answer engine,
    with the normal answer engine as its fallback. Everything else is written by the normal
    engine, with the fallback engine behind it. A screen ask gets the screen-answer rules
    either way, even when no screen-answer engine is configured. ``answer_fallback=False``
    leaves out the fallback engine (see `Session`'s ``answer_fallback``).
    """
    assert run.answer_engine is not None
    settings = run.settings
    if from_screen and run.screen_answer_engine is not None:
        return _AnswerRoute(
            engine=run.screen_answer_engine,
            provider=settings.screen_answer_provider,
            fallback=run.answer_engine,
            fallback_provider=settings.answer_provider,
            from_screen=True,
        )
    fallback = run.fallback_answer_engine if answer_fallback else None
    return _AnswerRoute(
        engine=run.answer_engine,
        provider=settings.answer_provider,
        fallback=fallback,
        fallback_provider=settings.answer_fallback_provider if fallback is not None else None,
        from_screen=from_screen,
    )


def _combined_failure(failures: list[BaseException]) -> BaseException:
    """The error to show when the answer and its fallback both failed: the first, naming both."""
    first, last = failures[0], failures[-1]
    if len(failures) == 1 or not isinstance(first, AnswerError):
        return first
    return AnswerError(first.code, f"{first}; the fallback failed too: {last}", status=first.status)


@dataclass(slots=True)
class _AnswerAttempt:
    """The fallback answer's request (see Session._stream_answer), kept for the record."""

    #: Why it was started: `slow` (no first token in time), `error` or `empty`.
    why: str
    provider: str | None = None
    model: str | None = None
    #: How it ended: `stop`, `error`, `stalled`, `empty`, or `overtaken` when the answer proper
    #: spoke first and this request was cancelled.
    reason: str | None = None
    #: Whether its text is the answer the candidate saw.
    shown: bool = False
    text: list[str] = field(default_factory=list)
    produced: int = 0
    started_at: datetime | None = None
    first_token_at: datetime | None = None
    ended_at: datetime | None = None
    key_fingerprint: str | None = None
    finish_reason: str | None = None
    error_code: str | None = None
    error_message: str | None = None


@dataclass(slots=True)
class _PrimaryStage:
    """The answer proper, which also runs in a child task -- and may be dropped.

    A child task rather than inline code in `_run_ask`, because the orchestrator has to be able
    to act on the pre-answer's verdict while this stage is blocked waiting for its first token:
    ~0.6s away on a good day, and much further when the model deliberates.
    """

    task: asyncio.Task | None = None
    #: How it ended, in answer_end's vocabulary. Read only when the stage is shown.
    reason: str = "stop"
    produced: int = 0
    #: Coalesced deltas not yet sent, which doubles as the hold buffer: nothing is flushed
    #: while the stage may still be abandoned, so this is where the answer waits for the
    #: verdict. Drained by `_run_primary` while it streams *and* by the orchestrator
    #: afterwards, which is how text produced before the decision gets out after it.
    buffer: list[str] = field(default_factory=list)
    #: `error` and `warning` frames this stage wants sent, deferred to the orchestrator rather
    #: than sent here -- and dropped entirely when the stage is abandoned. A red
    #: `answer_upstream` line under an ask the pre-answer answered perfectly well is a failure
    #: the candidate has to stop and interpret mid-sentence, about a request that no longer has
    #: anything to do with what is on their screen.
    frames: list[dict] = field(default_factory=list)
    #: Everything this stage generated, kept separately from `buffer` because that is drained
    #: as it flushes. This is the record, and on the abandoned path it is the *only* record:
    #: `_abandon_primary` throws away text that was generated and billed for, which is text
    #: nobody could previously look at to find out whether dropping it was the right call.
    text: list[str] = field(default_factory=list)
    #: False once the stage has been abandoned. The single most useful column in the schema:
    #: it is what makes `answer_quick_can_finish` measurable instead of a hope.
    shown: bool = True
    started_at: datetime | None = None
    first_token_at: datetime | None = None
    ended_at: datetime | None = None
    model: str | None = None
    #: Which of the provider's keys answered (see keypool.py), for the record.
    key_fingerprint: str | None = None
    #: The provider's own finish reason, which is not the same thing as `reason` above.
    finish_reason: str | None = None
    #: Set when this stage's request failed, so a failure is queryable rather than only
    #: visible in whatever the candidate saw.
    error_code: str | None = None
    #: The provider's own words for that failure, e.g. "gemini returned 503 (overloaded)".
    error_message: str | None = None
    #: How the answer proper's *own* request ended, when the fallback answered instead:
    #: `error`, `stalled`, `empty`, or `overtaken`. None when this request was the answer.
    attempt_reason: str | None = None
    #: The fallback request, when one was started.
    fallback: _AnswerAttempt | None = None
    #: The engines this ask's answer is written by; set before the stage starts.
    route: _AnswerRoute | None = None

    @property
    def answered_by_fallback(self) -> bool:
        return self.fallback is not None and self.fallback.shown


@dataclass(slots=True)
class _ScreenStage:
    """The screen analysis behind one answer proper, kept for the record.

    Not a task of its own: it runs at the head of `_run_primary`, which is the only thing that
    waits for it, so the pre-answer cannot be held up by it however slow it is.
    """

    #: Resolved by `on_screen` with the screenshots (a non-empty list, in the order taken), or
    #: None when the client could not take any. None here means no screenshot was announced,
    #: so there is nothing to wait for.
    image: asyncio.Future | None = None
    #: Screenshots the ask said are coming (`screen_count`), then how many actually arrived.
    count: int = 1
    #: The client asked from the screen (its screen-ask key). Decides which engine writes the
    #: answer even when screen reading is off and no screenshot is awaited.
    requested: bool = False
    #: How it ended: `stop` (read, and used), `nothing` (read, and nothing on screen was about
    #: the interview), `no_image`, `timeout`, `error`, or `superseded`.
    reason: str | None = None
    text: list[str] = field(default_factory=list)
    produced: int = 0
    #: Transcript characters sent along with the image (`screen_context_chars`).
    context_chars: int | None = None
    #: Whether the analysis made it into the answer's prompt.
    used: bool = False
    #: When the screenshot reached the server: as near to when it was taken as this side can
    #: tell. What a screen turn stored in the transcript records as its moment.
    captured_at: datetime | None = None
    started_at: datetime | None = None
    first_token_at: datetime | None = None
    ended_at: datetime | None = None
    model: str | None = None
    key_fingerprint: str | None = None
    finish_reason: str | None = None
    error_code: str | None = None
    error_message: str | None = None


@dataclass
class SourceState:
    source: int
    segmenter: VadSegmenter
    pending: deque[Utterance]
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    seq: int = 0
    last_frame_at: float = 0.0
    prompt_tail: str = ""
    #: Stateful caption decoder for this source. Fed straight from the audio path.
    captions: CaptionStream | None = None
    #: Frames waiting to go into the caption decoder. A queue rather than a task per frame,
    #: because a streaming decoder's state depends on receiving audio strictly in order.
    caption_frames: asyncio.Queue[CaptionJob] | None = None
    #: Sample index where the current caption segment began, for its `start` timestamp.
    caption_start: int = 0
    caption_drops: int = 0
    #: An utterance popped from `pending` and currently in the model. Shutdown has to wait for
    #: this too, otherwise the last sentence of the meeting is cancelled mid-transcription.
    busy: bool = False
    #: Timeline position (seconds) this source has been fully transcribed up to. Echo
    #: suppression waits on it so it can compare a mic line against the speaker line that
    #: actually overlaps it.
    completed_through: float = 0.0
    #: Loudness per 20 ms, for the acoustic echo test. None when that test is off.
    energy: EnergyTrack | None = None
    #: The current caption segment was found to be echo and cleared from the screen.
    caption_echo: bool = False
    #: A live caption from this source is on screen (sent, not yet cleared or cut).
    caption_shown: bool = False
    #: Sample position of the last acoustic echo check on the caption, to pace them.
    caption_checked_at: int = 0
    #: Strict mode's verdict on the live caption, and where it was last taken.
    caption_strict: bool = False
    caption_strict_at: int = 0
    #: Audio delivered against wall time, for the record and the slow-client warning.
    clock: AudioClock = field(default_factory=AudioClock)

    @property
    def idle(self) -> bool:
        return not self.pending and not self.busy


class Session:
    def __init__(
        self,
        *,
        session_id: str,
        settings: Settings,
        transcriber: Transcriber,
        sources: list[int],
        caption_engine: CaptionEngine | None = None,
        answer_engine: AnswerEngine | None = None,
        quick_answer_engine: AnswerEngine | None = None,
        screen_engine: ScreenEngine | None = None,
        #: Where the *answer* configuration comes from, as of each ask. The engines and the
        #: `answer_*` settings can be changed while this session is connected (see
        #: `runtime.py`), so they are read through here per ask rather than captured now.
        #: Omitted, the two engines above are pinned for the life of the session, which is what
        #: a directly-constructed `Session` and an injected fake engine both want.
        llm: LlmRuntimeHolder | None = None,
        recorder: SessionRecorder | None = None,
        #: The user's own output contracts, or `None` for the server's. Fixed for the life of
        #: the connection; the server's own are read per ask, as before.
        contracts: PromptContracts | None = None,
        #: Whether a slow answer may be raced by the fallback answer engine. Live sessions
        #: want it; the Interview Coach's replays do not (see `coach/replay.py`).
        answer_fallback: bool = True,
        #: Given, an ask's two stages go one after the other -- the answer proper only once
        #: the pre-answer has finished and said more is needed, with this awaited in between
        #: -- instead of together. The Interview Coach's replays send one request at a time
        #: (see `coach/pacer.py`); a live session never passes it.
        between_stages: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        self.session_id = session_id
        self._contracts = contracts
        self._answer_fallback = answer_fallback
        self._between_stages = between_stages
        #: Everything *except* the answer settings: the segmenter, the filters, echo, the
        #: language. Fixed for the life of the connection, because changing any of it under a
        #: live session would mean rebuilding the audio pipeline mid-utterance.
        self.settings = settings
        self.transcriber = transcriber
        self.caption_engine = caption_engine
        #: `LlmSettings()` -- the defaults -- rather than anything from `settings`: the answer
        #: configuration does not come from the environment (see config.py). A caller that
        #: needs it set passes a holder; `routes/stream.py` always does.
        self._llm = llm or LlmRuntimeHolder.fixed(
            LlmSettings(), answer_engine, quick_answer_engine, screen_engine
        )
        self.out: asyncio.Queue[dict] = asyncio.Queue(maxsize=OUT_QUEUE_SIZE)
        self.language = settings.resolved_language()
        #: Where finals, asks and answers are recorded, and where a reconnect's transcript
        #: comes back from. Defaults to a shared no-op rather than `None` so the six call
        #: sites below stay unconditional: an `if` at each of them would put a branch on the
        #: audio path for a feature that is turned off. Its lifecycle belongs to the route
        #: that opened it, not to this session -- see `close`.
        self._recorder: SessionRecorder = recorder or NULL_RECORDER

        self._filter = HallucinationFilter(
            max_no_speech_prob=settings.max_no_speech_prob,
            min_avg_logprob=settings.min_avg_logprob,
            max_compression_ratio=settings.max_compression_ratio,
            denylist=settings.hallucination_denylist,
            suppress_immediate_repeat=settings.suppress_immediate_repeat,
        )
        self._echo = (
            EchoSuppressor(
                overlap_ratio=settings.echo_overlap_ratio,
                jaccard=settings.echo_jaccard,
                containment=settings.echo_containment,
                token_fuzz=settings.echo_token_fuzz,
                window_s=settings.echo_window_s,
            )
            if settings.echo_suppression
            else None
        )
        self._echo_warned = False
        #: Per-frame echo veto for the mic's segmenter (see `EchoGate`), and the mic sample
        #: position where echo was last heard, which is what arms it.
        self._echo_gate: EchoGate | None = None
        self._echo_heard_at: int | None = None
        self._echo_watched_at = 0

        self._sources: dict[int, SourceState] = {s: self._make_source(s) for s in sources}
        self._tasks: list[asyncio.Task] = []
        #: Short writes started off an answer's path -- a screen reading going into the
        #: transcript. Waited for, briefly, on close, so the recorder's last snapshot has them.
        self._background: set[asyncio.Task] = set()
        self._closing = False
        #: At most one answer in flight; a new ask cancels its predecessor.
        self._ask: asyncio.Task | None = None
        #: Its two stage tasks, tracked on the session as well as inside `_run_ask` so `close`
        #: can be certain neither outlives the socket: a cancelled-but-unawaited stream is
        #: still inside an httpx streaming response, and the lifespan closes that connection
        #: pool the moment the session returns.
        self._quick: asyncio.Task | None = None
        self._primary: asyncio.Task | None = None
        #: The ask waiting for its screenshot, and the future `on_screen` resolves. One at a
        #: time, like the ask itself: a screenshot for any other ask_id is a late one for an ask
        #: that has been superseded, and is dropped.
        self._screen: tuple[str, asyncio.Future] | None = None

    def _make_source(self, source: int) -> SourceState:
        s = self.settings
        return SourceState(
            source=source,
            segmenter=VadSegmenter(
                source,
                vad_mode=s.vad_mode,
                frame_ms=s.vad_frame_ms,
                hangover_ms=s.hangover_ms,
                preroll_ms=s.preroll_ms,
                min_utterance_ms=s.min_utterance_ms,
                soft_flush_ms=s.soft_flush_ms,
                soft_flush_pause_ms=s.soft_flush_pause_ms,
                max_utterance_ms=s.max_utterance_ms,
                max_gap_ms=s.max_gap_ms,
                min_snr_db=s.vad_min_snr_db,
                min_level_db=s.vad_min_level_db,
                noise_window_ms=s.vad_noise_window_ms,
                vote_frames=s.vad_vote_frames,
                vote_min=s.vad_vote_min,
                min_periodicity=s.vad_min_periodicity,
                min_pitched_ms=s.vad_min_pitched_ms,
                veto=self._mic_frame_is_echo if source == SOURCE_MIC and self._gate_on() else None,
            ),
            pending=deque(maxlen=s.pending_per_source),
            captions=self._new_caption_stream(),
            caption_frames=asyncio.Queue(maxsize=CAPTION_QUEUE_FRAMES),
            energy=(
                EnergyTrack()
                if s.echo_suppression and s.echo_acoustic and source in (SOURCE_MIC, SOURCE_SPEAKER)
                else None
            ),
        )

    def _gate_on(self) -> bool:
        s = self.settings
        return s.echo_suppression and s.echo_acoustic and s.echo_gate

    def _new_caption_stream(self) -> CaptionStream | None:
        if self.caption_engine is None or not self.caption_engine.loaded:
            return None
        try:
            return self.caption_engine.create_stream()
        except Exception:
            logger.exception("could not start a caption stream; finals only for this source")
            return None

    # ------------------------------------------------------------------ lifecycle

    async def start(self) -> None:
        for state in self._sources.values():
            self._tasks.append(
                asyncio.create_task(
                    self._worker(state), name=f"transcribe-{SOURCE_NAMES[state.source]}"
                )
            )
            if state.captions is not None:
                self._tasks.append(
                    asyncio.create_task(
                        self._caption_loop(state), name=f"captions-{SOURCE_NAMES[state.source]}"
                    )
                )
        self._tasks.append(asyncio.create_task(self._watchdog(), name="idle-watchdog"))

    async def close(self, drain_timeout: float = 20.0) -> None:
        """Flush pending audio, let the queued utterances finish, then stop."""
        self._closing = True
        # Before the drain loop, not after: a provider that has stopped sending would
        # otherwise hold the socket open for the whole `drain_timeout` while `out.join()`
        # waits on a writer that has nothing left to write.
        #
        # All three tasks, and awaited rather than just cancelled: an unawaited stage task is
        # still inside `httpx`'s streaming response, and the lifespan closes that pool next.
        # The orchestrator first, so it stops trying to send.
        self._release_screen()
        for name in ("_ask", "_quick", "_primary"):
            task = getattr(self, name)
            if task is not None:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
                setattr(self, name, None)
        if self._background:
            await asyncio.wait(set(self._background), timeout=min(drain_timeout, 2.0))

        for state in self._sources.values():
            utterance = state.segmenter.flush("flush")
            if utterance is not None:
                self._enqueue(state, utterance)
            state.wake.set()

        deadline = time.monotonic() + drain_timeout
        while time.monotonic() < deadline:
            if all(s.idle for s in self._sources.values()):
                break
            await asyncio.sleep(0.05)

        for state in self._sources.values():
            await self._flush_captions(state)

        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._tasks.clear()

        for state in self._sources.values():
            if state.captions is not None:
                state.captions.close()
                state.captions = None

    async def _flush_captions(self, state: SourceState) -> None:
        """Drain the caption decoder on the way out, so nothing is left mid-decode."""
        if state.captions is None:
            return
        try:
            await state.captions.flush()
        except Exception:
            logger.debug("source %s: caption flush failed", state.source, exc_info=True)

    # ------------------------------------------------------------------ inbound

    def on_audio(self, source: int, sample_index: int, pcm: memoryview | bytes) -> None:
        state = self._sources.get(source)
        if state is None:
            # A source the client did not announce in its hello; accept it anyway.
            state = self._sources[source] = self._make_source(source)
            self._tasks.append(
                asyncio.create_task(
                    self._worker(state), name=f"transcribe-{SOURCE_NAMES.get(source, source)}"
                )
            )
        state.last_frame_at = time.monotonic()
        state.clock.feed(sample_index, len(pcm) // 2, state.last_frame_at)
        if state.energy is not None:
            state.energy.feed(pcm, sample_index)
        if source == SOURCE_MIC:
            self._watch_for_echo(sample_index + len(pcm) // 2)
        speaking_before = state.segmenter.in_speech
        utterances = state.segmenter.feed(pcm, sample_index)
        speaking_after = state.segmenter.in_speech
        if source == SOURCE_MIC and speaking_after and not speaking_before and not utterances:
            # Your voice starts here. Whatever the decoder made of the noise or the meeting
            # audio before it was never shown, and must not lead this caption either.
            self._queue_caption_reset(state)
        self._queue_caption_frame(state, pcm, sample_index, speaking_before, speaking_after)
        for utterance in utterances:
            self._enqueue(state, utterance)
            # Cut the caption line where the utterance was cut, so caption segments and
            # finals describe the same span and the handoff between them is unambiguous.
            self._queue_caption_reset(state)
        if speaking_before and not speaking_after and not utterances:
            # The segmenter closed an utterance and threw it away: no final is coming.
            self._queue_caption_reset(state, clear=True)

    def on_flush(self, source: int | None = None) -> None:
        if source is None:
            targets: list[SourceState] = list(self._sources.values())
        else:
            # `.get`, not `[...]`: a client naming a source we never opened would otherwise
            # raise KeyError out of the control handler and take the whole session with it.
            state = self._sources.get(source)
            targets = [state] if state is not None else []
        for state in targets:
            utterance = state.segmenter.flush("flush")
            if utterance is not None:
                self._enqueue(state, utterance)

    def on_source_restart(self, source: int) -> None:
        state = self._sources.get(source)
        if state is None:
            return
        utterance = state.segmenter.flush("flush")
        if utterance is not None:
            self._enqueue(state, utterance)
        state.segmenter.reset(hard=True)
        state.prompt_tail = ""
        state.clock.restart()
        if state.energy is not None:
            state.energy.reset()
        # Either device changing changes the echo path -- a headset plugged in may have
        # removed it altogether -- so what the gate learned no longer applies.
        if self._echo_gate is not None:
            self._echo_gate.reset()
        self._echo_heard_at = None
        # A fresh decoder rather than reset(): reset() is a soft one that keeps the encoder
        # cache and a couple of decoder tokens from audio that is no longer related.
        if state.captions is not None:
            state.captions.close()
            state.captions = self._new_caption_stream()
        state.caption_start = 0

    def on_ask(self, msg: dict) -> None:
        """ "What should I say?" -- validate and spawn. Synchronous and cheap, like on_audio.

        Every path out of here, including every rejection, ends in exactly one
        ``answer_end``. A client whose "thinking" indicator never clears is the worst
        failure this feature can have, so that is an invariant rather than a nicety. The
        pre-answer stage never contributes one -- and when it turns out to *be* the answer, so
        that the answer proper is dropped on purpose, there is still exactly one: the
        orchestrator owns it either way.
        """
        ask_id = msg.get("ask_id")
        prompt = msg.get("system_prompt")
        transcript = msg.get("transcript")
        if not isinstance(ask_id, str) or not ask_id:
            # No usable id to answer against: the client filters the stream by ask_id, so an
            # id we invented here would be discarded anyway.
            self.warn("bad_ask", "ask needs a non-empty string ask_id")
            return
        # A blank prompt is fine: it is only the client's notes for this interview, and the
        # server's own brief says what an answer is for. A missing one is a malformed ask.
        if not isinstance(prompt, str):
            self._reject(ask_id, "bad_ask", "ask needs a string system_prompt")
            return
        # `transcript` is now an optional *fallback*: the server has its own, and a client told
        # so in `ready` stops sending one. So there is no transcript check here any more --
        # which would reject every ask from such a client. The real gate moved into `_run_ask`,
        # after resolution, where what is actually going to be answered is known. It is still a
        # gate: without it a buggy client's empty ask would fire two provider requests at
        # nothing and show the candidate a confident hallucination mid-interview.
        fallback = transcript if isinstance(transcript, str) and transcript.strip() else None
        # A question the candidate typed, sent in place of "What should I say?". Optional;
        # blank means the ask key was pressed.
        question = msg.get("question")
        if question is not None and not isinstance(question, str):
            self._reject(ask_id, "bad_ask", "question must be a string")
            return
        question = (question or "").strip() or None
        if question is not None and len(question) > MAX_QUESTION_CHARS:
            self._reject(ask_id, "bad_ask", f"question is longer than {MAX_QUESTION_CHARS} chars")
            return
        # The answer configuration, as of now, for this ask and no other. Taken here rather
        # than inside `_run_ask` because the two decisions below -- is this ask too big, and is
        # there an engine at all -- are already part of answering it, and a snapshot taken
        # after them could disagree with them. Synchronous, so nothing can interleave.
        run = self._llm.current()
        if len(prompt) + len(fallback or "") > run.settings.answer_max_request_chars:
            # Bounds the *client-supplied* part, which is all this ever did. A server-owned
            # transcript is bounded by `ask_context_chars` instead, at render time.
            self._reject(ask_id, "bad_ask", "ask is larger than answer_max_request_chars")
            return

        # A second press means "forget that one, try again" -- every task of it. The outgoing
        # ask reports its own `superseded` end from its CancelledError handler; the stages
        # report nothing, ever.
        for task in (self._ask, self._quick, self._primary):
            if task is not None and not task.done():
                task.cancel()
        self._release_screen()

        if run.answer_engine is None:
            self._reject(
                ask_id,
                "answer_unavailable",
                "this server has no answer engine configured: add a provider key with "
                "POST /v1/config/llm/keys/<provider>",
                reason="unavailable",
            )
            return

        # A screenshot follows this ask when the client said so, as its own message: the client
        # sends the ask first so that taking and uploading the screenshot never delays the
        # pre-answer. Only the answer proper waits for it (see `_analyse_screen`).
        screen = _ScreenStage(requested=msg.get("screen") is True)
        count = msg.get("screen_count")
        if isinstance(count, int) and not isinstance(count, bool) and count > 1:
            screen.count = min(count, MAX_SCREEN_IMAGES)
        if screen.requested and run.screen_engine is not None:
            screen.image = asyncio.get_running_loop().create_future()
            self._screen = (ask_id, screen.image)

        self._ask = asyncio.create_task(
            self._run_ask(ask_id, prompt, fallback, run, question=question, screen=screen),
            name=f"ask-{ask_id[:8]}",
        )

    def on_screen(self, msg: dict) -> None:
        """The screenshots an ask said were coming. Synchronous: it only hands them over.

        A message without one means the client could not take any, and lets the answer proper
        stop waiting rather than sit out `screen_wait_s`. Bad images are dropped and logged
        rather than shown; when none is left the answer is still coming, without the screen.
        """
        ask_id = msg.get("ask_id")
        pending = self._screen
        if pending is None or pending[0] != ask_id:
            # A late screenshot for a superseded ask, or one nobody asked for.
            return
        future = pending[1]
        self._screen = None
        if future.done():
            return
        images, problems = screen_images(msg)
        if problems:
            logger.warning(
                "session %s: ignoring screenshots for ask %s: %s",
                self.session_id,
                ask_id,
                "; ".join(problems),
            )
        future.set_result(images or None)

    def _release_screen(self) -> None:
        """Stop waiting for a screenshot. Resolved with None rather than cancelled, so a stage
        still awaiting it moves on instead of being interrupted by somebody else's cancel."""
        pending, self._screen = self._screen, None
        if pending is not None and not pending[1].done():
            pending[1].set_result(None)

    # ------------------------------------------------------------------ outbound

    def _send(self, message: dict) -> None:
        try:
            self.out.put_nowait(message)
        except asyncio.QueueFull:
            logger.warning("session %s: outbound queue full, dropping message", self.session_id)

    def deliver(self, message: dict) -> None:
        """Send this client something from outside the session: a shared session's guests and
        their actions (see ``rooms.py``). Dropped when the queue is full, like a caption."""
        self._send(message)

    async def _send_async(self, message: dict) -> None:
        """Send with backpressure instead of dropping.

        ``_send``'s drop-on-full policy is right for captions, which are disposable, and
        survivable for finals. It is wrong for answer deltas: a dropped delta silently
        mangles the middle of text the candidate is about to read out loud. The answer runs
        in its own task, so waiting for queue space is exactly the right thing to do.
        """
        await self.out.put(message)

    def _reject(self, ask_id: str, code: str, message: str, reason: str = "error") -> None:
        """Refuse an ask, told twice: once as a warning, once as the terminal answer_end."""
        self.warn(code, message)
        self._send({"type": "answer_end", "ask_id": ask_id, "reason": reason})

    def warn(self, code: str, message: str, source: int | None = None) -> None:
        payload: dict = {"type": "warning", "code": code, "message": message}
        if source is not None:
            payload["source"] = source
        self._send(payload)

    def _record_discard(
        self,
        kind: str,
        state: SourceState,
        utterance: Utterance,
        *,
        text: str | None = None,
        detail: dict | None = None,
    ) -> None:
        """Note something the pipeline deleted on purpose.

        Synchronous and fire-and-forget, because one of its callers is ``_enqueue`` on the
        WebSocket receive loop. ``text`` is None for an overload drop, which happened before
        there was any text to have.
        """
        # Guarded for the same reason as `append_final`: one caller is `_enqueue` on the
        # WebSocket receive loop, where an exception would take the whole session down over a
        # diagnostic nobody asked for.
        try:
            self._recorder.discard(
                DiscardRecord(
                    kind=kind,  # type: ignore[arg-type]
                    source=state.source,
                    at=datetime.now(UTC),
                    text=text,
                    start=utterance.start,
                    end=utterance.end,
                    detail=detail or {},
                )
            )
        except Exception:
            logger.exception("session %s: could not record a discarded turn", self.session_id)

    def _enqueue(self, state: SourceState, utterance: Utterance) -> None:
        if len(state.pending) == state.pending.maxlen:
            # Dropping the oldest keeps the transcript close to real time; dropping silently
            # would just look like the server losing words, so tell the client.
            dropped = state.pending.popleft()
            self.warn(
                "overload",
                "server is behind: dropped an utterance. Try a smaller MS_WHISPER_MODEL.",
                state.source,
            )
            # No text: this audio was never transcribed, and never will be. But the hole it
            # leaves in the transcript is otherwise completely invisible, and it is the single
            # thing that makes "the model answered the wrong question" diagnosable afterwards.
            self._record_discard("overload", state, dropped)
        state.pending.append(utterance)
        state.wake.set()

    # ------------------------------------------------------------------ workers

    async def _worker(self, state: SourceState) -> None:
        while True:
            if not state.pending:
                state.wake.clear()
                await state.wake.wait()
                continue
            utterance = state.pending.popleft()
            state.busy = True
            try:
                await self._transcribe_final(state, utterance)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("source %s: transcription failed", state.source)
                self._send(
                    {
                        "type": "error",
                        "code": "transcribe_failed",
                        "message": "transcription failed",
                    }
                )
            finally:
                # Advance the timeline even if the text was filtered out, so a mic worker
                # waiting on this source is never left hanging.
                state.completed_through = max(state.completed_through, utterance.end)
                state.busy = False

    async def _transcribe_final(self, state: SourceState, utterance: Utterance) -> None:
        audio = pcm_to_float32(utterance.pcm)
        result = await self.transcriber.transcribe(
            audio, language=self.language, prompt=state.prompt_tail or None
        )
        seq = state.seq
        state.seq += 1

        logger.debug(
            "source %s seq %d: %.2fs audio -> %.2fs transcribe (%s)",
            state.source,
            seq,
            utterance.duration,
            result.elapsed,
            utterance.reason,
        )

        text = self._filter.clean(state.source, result)
        if text and self._is_prompt_echo(state, text):
            logger.debug("source %s: dropping prompt echo: %s", state.source, text)
            self._record_discard("prompt_echo", state, utterance, text=text)
            text = ""
        if not text:
            # The filter rejected it. Recorded rather than simply dropped: every threshold it
            # applies is tuned against text exactly like this, and until now the evidence was
            # destroyed at the moment it was produced.
            if result.text.strip():
                self._record_discard(
                    "hallucination",
                    state,
                    utterance,
                    text=result.text,
                    detail=_filter_detail(result),
                )
            self._settle_partials(state, utterance)
            return

        if state.source == SOURCE_MIC and self._echo is not None:
            echo = await self._maybe_suppress_echo(state, utterance, text)
            if echo is not None:
                self._record_discard("echo", state, utterance, text=text, detail=echo)
                self._settle_partials(state, utterance)
                # A final would have replaced the caption on screen; there is none coming.
                self._clear_caption(state)
                return
        if state.source == SOURCE_SPEAKER and self._echo is not None:
            self._echo.note_speaker_final(utterance.start, utterance.end, text)

        if self.settings.prompt_tail_chars > 0:
            state.prompt_tail = text[-self.settings.prompt_tail_chars :]

        self._send(
            {
                "type": "final",
                "source": state.source,
                "seq": seq,
                "text": text,
                "start": round(utterance.start, 3),
                "end": round(utterance.end, 3),
                "reason": utterance.reason,
            }
        )
        # Immediately after the send, and never before it. Two reasons, and both matter:
        # `_send` is a `put_nowait` so this cannot delay the line reaching the screen, and
        # keeping the two adjacent is what guarantees the stored order is the order the
        # candidate saw. Move this and the transcript starts disagreeing with the transcript.
        #
        # Guarded here as well as inside the recorder, and not out of tidiness. This runs
        # inside `_worker`, whose own handler reports a failure to the client as
        # `transcribe_failed` -- so an exception escaping would tell the candidate that
        # transcription broke, about a line that is already on their screen, because a database
        # was unreachable. A store failure has to be invisible, and that cannot depend on every
        # present and future recorder being perfectly defensive.
        try:
            await self._recorder.append_final(
                source=state.source,
                text=text,
                start=utterance.start,
                end=utterance.end,
                seq=seq,
                reason=utterance.reason,
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("session %s: could not record a transcript turn", self.session_id)

    def _settle_partials(self, state: SourceState, utterance: Utterance) -> None:
        """No final is coming for this utterance, so its captions must not linger in asks."""
        try:
            self._recorder.settle_partials(state.source, utterance.end)
        except Exception:
            logger.exception("session %s: could not settle live captions", self.session_id)

    async def _await_speaker_catchup(self, speaker: SourceState, until: float) -> None:
        """Block until the speaker channel has been transcribed up to ``until`` seconds.

        Returns early once the speaker source has nothing queued, in flight, or in progress,
        because then nothing is coming that could cover this range. Capped by
        ``echo_hold_ms`` so a genuinely simultaneous mic line is never delayed indefinitely.
        """
        deadline = time.monotonic() + self.settings.echo_hold_ms / 1000
        while time.monotonic() < deadline:
            if speaker.completed_through >= until:
                return
            if speaker.idle and not speaker.segmenter.in_speech:
                return
            await asyncio.sleep(0.05)

    def _is_prompt_echo(self, state: SourceState, text: str) -> bool:
        if not state.prompt_tail:
            return False
        norm, prompt = normalize_text(text), normalize_text(state.prompt_tail)
        return bool(norm) and bool(prompt) and norm in prompt

    def _acoustic_match(self, start_sample: int, end_sample: int) -> EnvelopeMatch | None:
        """How closely a stretch of mic audio follows the speaker channel, or ``None`` when
        there is nothing to compare (too short, no speech on the speaker side, no clock)."""
        mic = self._sources.get(SOURCE_MIC)
        speaker = self._sources.get(SOURCE_SPEAKER)
        if mic is None or speaker is None or mic.energy is None or speaker.energy is None:
            return None
        s = self.settings
        return envelope_correlation(
            mic.energy,
            speaker.energy,
            start_sample,
            end_sample,
            max_lag_ms=s.echo_acoustic_max_lag_ms,
            lead_ms=s.echo_acoustic_lead_ms,
            min_frames=max(1, s.echo_acoustic_min_ms // 20),
        )

    def _acoustic_echo(self, start_sample: int, end_sample: int) -> EnvelopeMatch | None:
        """The acoustic echo test over a stretch of mic audio: a match, or ``None``."""
        match = self._acoustic_match(start_sample, end_sample)
        if match is None or match.correlation < self.settings.echo_acoustic_correlation:
            return None
        self._heard_echo(end_sample)
        return match

    def _heard_echo(self, at_sample: int) -> None:
        """The acoustic test found echo ending here: arm the per-frame gate."""
        if self._echo_heard_at is None:
            logger.info("session %s: echo heard on the mic; gating it out", self.session_id)
        self._echo_heard_at = max(self._echo_heard_at or 0, at_sample)
        # Now, rather than when a mic line is first suppressed: with the gate armed, that may
        # never happen, and this is the one warning that tells the candidate to fix it properly.
        self._warn_echo()

    def _warn_echo(self) -> None:
        if self._echo_warned:
            return
        self._echo_warned = True
        self.warn(
            "echo",
            "your microphone is picking up the meeting audio, so what you say while they "
            "are talking is not transcribed; use headphones for a clean transcript",
            SOURCE_MIC,
        )

    def _watch_for_echo(self, end_sample: int) -> None:
        """Run the acoustic test over the last few seconds of the mic, every half second.

        Independent of the mic's segmenter on purpose. Once the gate is armed it keeps the
        echo from ever becoming an utterance -- so utterances can no longer be what tells us
        the echo is still there, and this is.
        """
        if not self._gate_on() or end_sample - self._echo_watched_at < _ECHO_WATCH_EVERY:
            return
        self._echo_watched_at = end_sample
        self._acoustic_echo(end_sample - _ECHO_WATCH_WINDOW, end_sample)

    def _gate(self) -> EchoGate | None:
        speaker = self._sources.get(SOURCE_SPEAKER)
        if speaker is None or speaker.energy is None:
            return None
        if self._echo_gate is None:
            s = self.settings
            self._echo_gate = EchoGate(
                speaker.energy,
                margin_db=s.echo_gate_margin_db,
                max_lag_ms=s.echo_acoustic_max_lag_ms,
                lead_ms=s.echo_acoustic_lead_ms,
            )
        return self._echo_gate

    def _echo_armed(self, at_sample: int) -> bool:
        """Has this meeting's mic been heard picking up the meeting audio, recently enough?"""
        heard = self._echo_heard_at
        hold = self.settings.echo_gate_hold_s * SAMPLE_RATE
        return heard is not None and at_sample - heard < hold

    def _mic_frame_is_echo(self, frame_start: int, level_db: float) -> bool:
        """The mic segmenter's veto: is this frame only the meeting audio coming back?"""
        gate = self._gate()
        if gate is None:
            return False
        speaker = self._sources[SOURCE_SPEAKER]
        return gate.is_echo(
            frame_start,
            level_db,
            speaker.segmenter.noise_floor_db,
            armed=self._echo_armed(frame_start),
        )

    def _over_the_meeting(self, start_sample: int, end_sample: int) -> float | None:
        """Strict mode: once echo has been heard, how much of this stretch of mic audio was
        said while the meeting audio was playing -- or ``None`` when that does not apply.

        On laptop speakers the two tests above judge each clip on its own, and a clip of echo
        they are unsure about is printed as yours. Once the mic has demonstrably been hearing
        the meeting, being unsure is not good enough: a mic line spoken mostly over the meeting
        audio is dropped. What it costs is your words said over the interviewer's, and only
        until headphones go in -- answers, said while they listen, are kept.
        """
        if not (self._gate_on() and self.settings.echo_strict) or not self._echo_armed(
            start_sample
        ):
            return None
        gate = self._gate()
        if gate is None:
            return None
        floor = self._sources[SOURCE_SPEAKER].segmenter.noise_floor_db
        return gate.playing_fraction(start_sample, end_sample, floor)

    async def _maybe_suppress_echo(
        self, state: SourceState, utterance: Utterance, text: str
    ) -> dict | None:
        """Why this mic final is an echo of the meeting audio, or ``None`` if it is not."""
        assert self._echo is not None
        speaker = self._sources.get(SOURCE_SPEAKER)
        if speaker is None:
            return None
        # The sound first, and on every mic final: it needs no speaker transcript, so it neither
        # waits for one nor misses when the transcriber writes the echo as different words. And
        # it does not wait for the speaker channel's segmenter either, which is still inside a
        # long turn when the echo of its start comes back.
        match = self._acoustic_match(utterance.start_sample, utterance.end_sample)
        if match is not None and match.correlation >= self.settings.echo_acoustic_correlation:
            self._heard_echo(utterance.end_sample)
            detail = {
                "method": "acoustic",
                "correlation": round(match.correlation, 3),
                "lag_ms": match.lag_ms,
            }
        else:
            if match is not None and match.correlation >= 0.4:
                # Kept, but close enough to be worth knowing about when tuning the threshold.
                logger.info(
                    "session %s: kept mic final over meeting audio (r=%.2f at %d ms): %s",
                    self.session_id,
                    match.correlation,
                    match.lag_ms,
                    text[:80],
                )
            playing = self._over_the_meeting(utterance.start_sample, utterance.end_sample)
            if playing is not None and playing >= self.settings.echo_strict_overlap:
                return {"method": "strict", "playing": round(playing, 3)}
            if not self._echo.overlaps_speaker_speech(
                utterance.start, utterance.end, speaker.segmenter.speech_intervals
            ):
                return None
            # There is overlapping speaker speech, but the speaker utterance that covers it is
            # very likely still inside the model -- transcription takes seconds, far longer than
            # any fixed hold worth imposing. So wait for that specific utterance to come back
            # rather than for a timeout. The wait happens on the mic worker, which also keeps
            # this source's output in order.
            if not self._echo.is_echo(utterance.start, utterance.end, text):
                await self._await_speaker_catchup(speaker, utterance.end)
                if not self._echo.is_echo(utterance.start, utterance.end, text):
                    return None
            detail = {"method": "text"}
        self._warn_echo()
        return detail

    # ------------------------------------------------------------------ captions

    def _queue_caption_frame(
        self,
        state: SourceState,
        pcm: memoryview | bytes,
        sample_index: int,
        speaking: bool,
        voice: bool = True,
    ) -> None:
        if state.captions is None or state.caption_frames is None:
            return
        job = CaptionJob(pcm_to_float32(pcm), speaking, sample_index + len(pcm) // 2, voice)
        try:
            state.caption_frames.put_nowait(job)
        except asyncio.QueueFull:
            # The decoder has ~7x headroom at measured RTF, so this means something is badly
            # wrong. Drop rather than grow without bound; captions are disposable.
            state.caption_drops += 1
            if state.caption_drops % 50 == 1:
                logger.warning(
                    "source %s: caption decoder behind, dropped %d frames",
                    state.source,
                    state.caption_drops,
                )

    def _queue_caption_reset(self, state: SourceState, *, clear: bool = False) -> None:
        if state.caption_frames is None:
            return
        with contextlib.suppress(asyncio.QueueFull):
            state.caption_frames.put_nowait(CaptionJob(None, False, 0, clear=clear))

    async def _caption_loop(self, state: SourceState) -> None:
        """Feed queued frames into the decoder, in order."""
        assert state.caption_frames is not None
        fed_through = 0
        while True:
            job = await state.caption_frames.get()
            if job.audio is None:
                if job.clear:
                    self._clear_caption(state)
                if state.captions is not None:
                    state.captions.reset()
                # The decoder's new segment starts at the current stream position, not at
                # the utterance's last voiced sample: the cut is only decided one VAD
                # hangover later, and the decoder has already consumed that silence.
                state.caption_start = fed_through
                state.caption_echo = False
                state.caption_shown = False
                continue
            if fed_through == 0:
                # The first frame: the timeline need not start at 0 (the desktop client stamps
                # frames from its audio clock), and the first segment starts where it does.
                state.caption_start = job.at_sample - len(job.audio)
            fed_through = job.at_sample
            await self._caption_feed(state, job.audio, job.speaking, job.at_sample, job.voice)

    def _caption_is_echo(self, state: SourceState, end_sample: int) -> bool:
        """Is the mic's live caption the meeting audio coming back? Then take it off screen.

        Tested over the last few seconds of the segment rather than all of it, so a caption
        that starts as the user's own words and turns into echo is still caught.
        """
        if self._echo is None or state.energy is None:
            return False
        if state.caption_echo:
            return True
        # At most every 200 ms: the test is a few dozen small array operations, and the caption
        # path runs every 20 ms per source.
        if end_sample - state.caption_checked_at < SAMPLE_RATE // 5:
            return False
        state.caption_checked_at = end_sample
        start = max(state.caption_start, end_sample - 3 * SAMPLE_RATE)
        if self._acoustic_echo(start, end_sample) is None:
            return False
        state.caption_echo = True
        # Clear what is already showing; the final will be checked the same way.
        self._clear_caption(state)
        return True

    def _caption_over_the_meeting(self, state: SourceState, end_sample: int) -> bool:
        """Strict mode for the live caption: is the last second and a half of it mostly said
        over the meeting audio? Rechecked every 200 ms, and not sticky, so a caption that
        starts over the interviewer's last words shows as soon as they stop."""
        if end_sample - state.caption_strict_at >= SAMPLE_RATE // 5:
            state.caption_strict_at = end_sample
            start = max(state.caption_start, end_sample - 3 * SAMPLE_RATE // 2)
            playing = self._over_the_meeting(start, end_sample)
            state.caption_strict = (
                playing is not None and playing >= self.settings.echo_strict_overlap
            )
        return state.caption_strict

    def _clear_caption(self, state: SourceState) -> None:
        """Take this source's live caption off the screen (an empty partial), if one is up."""
        if not state.caption_shown:
            return
        state.caption_shown = False
        at = round(state.caption_start / SAMPLE_RATE, 3)
        self._send({"type": "partial", "source": state.source, "text": "", "start": at, "end": at})
        with contextlib.suppress(Exception):
            self._recorder.note_partial(state.source, "", at)

    async def _caption_feed(
        self,
        state: SourceState,
        audio: np.ndarray,
        speaking: bool,
        start_sample: int,
        voice: bool = True,
    ) -> None:
        """Push one audio frame into the caption decoder and emit anything new.

        Driven straight off the receive path rather than a polling loop: the streaming model
        emits tokens as audio arrives, so there is nothing to poll for.
        """
        if state.captions is None:
            return
        try:
            update = await state.captions.feed(audio, speaking=speaking)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("source %s: caption decode failed, dropping captions", state.source)
            state.captions = None
            self.warn(
                "captions_failed",
                "live captions stopped; the accurate transcript will continue",
                state.source,
            )
            return
        # Checked even when the caption did not change: a short echoed phrase can stop
        # updating before there is enough audio to judge it, and would otherwise stay up.
        has_text = update is not None and bool(update.text)
        if state.source == SOURCE_MIC and (has_text or state.caption_shown):
            if self._caption_is_echo(state, start_sample):
                return
        if state.source == SOURCE_MIC and self._caption_over_the_meeting(state, start_sample):
            # Strict mode: said while the meeting audio plays. The final decides for good.
            self._clear_caption(state)
            return
        if update is None or not update.text:
            return
        if state.source == SOURCE_MIC and not voice:
            # Decoded, but not shown: the segmenter does not hear a voice here. The decoder is
            # reset where the next utterance begins, so none of this leads that caption.
            return
        state.caption_shown = True

        segment_start = state.caption_start / SAMPLE_RATE
        # `end` is when the last word was *spoken*, from the model's own token timestamps,
        # not when the message happened to be built. That is what makes caption latency
        # measurable rather than tautological.
        if update.last_token_time is not None:
            end = segment_start + update.last_token_time
        else:
            end = start_sample / SAMPLE_RATE

        # No `seq`: the utterance this describes has not been counted yet, so the final
        # counter would be off by one. Captions are keyed by (source, start).
        self._send(
            {
                "type": "partial",
                "source": state.source,
                "text": update.text,
                "committed": update.committed,
                "start": round(segment_start, 3),
                "end": round(end, 3),
            }
        )
        # Retained for the ask path, which needs it more than it looks. Whisper's final lands
        # ~4s after the interviewer stops talking and the candidate presses the key well inside
        # that window, so at ask time the question often exists *only* as this caption. The
        # client has always folded it into the prompt; now the server has to as well.
        # Synchronous and in-memory -- the caption decoder must be drained promptly, so this
        # path takes no I/O. Guarded because the caption loop drops captions entirely on an
        # unexpected error, and losing live captions to a bookkeeping failure would be a poor
        # trade.
        try:
            self._recorder.note_partial(state.source, update.text, round(segment_start, 3))
        except Exception:
            logger.exception("session %s: could not note a live caption", self.session_id)

    # ------------------------------------------------------------------ answers

    def _clamp_transcript(self, text: str, system_prompt: str, run: LlmRuntime) -> str:
        """Trim the transcript to the answer proper's budget, and to a hard ceiling.

        Two limits, because neither alone is enough now. ``ask_context_chars`` takes over from
        the cap the client used to apply, so the prompt stays the size it has always been.
        ``answer_max_request_chars`` is the backstop: it used to bound this path implicitly,
        since the transcript arrived in a message it was checked against, and a server-owned
        transcript bypasses that entirely. Note that ``recent_transcript`` treats a limit of 0
        or less as "no trim", so a budget of 0 would otherwise ship a six-hour meeting.
        """
        budget = run.settings.ask_context_chars
        ceiling = run.settings.answer_max_request_chars - len(system_prompt)
        if ceiling > 0:
            budget = min(budget, ceiling) if budget > 0 else ceiling
        return recent_transcript(text, max_chars=budget)

    async def _resolve_transcript(self, fallback: str | None) -> ResolvedTranscript:
        """What this ask will be answered from. **Cannot raise, and cannot hang.**

        That is the whole contract, and both halves are load-bearing. ``_run_ask`` is the
        single owner of the exactly-one-``answer_end`` invariant and this is the first thing it
        does, so an exception escaping here -- or a store that simply never answers -- would
        leave a client's "thinking" indicator spinning forever, which is the worst failure this
        feature has.

        The timeout lives *here*, not in the store. A recorder is free to bound its own waits
        and the real one does, but a bound that only exists inside the implementation is no
        bound at all: it covers the blocking this version happens to know about, and the one
        that matters is the blocking nobody predicted. Wrapping the call means every recorder
        is bounded, including a future one and including the real one on a path where its own
        socket timeout fails to fire.

        And it is the right length for the reason the wait exists at all: this sits in the two
        seconds the candidate has to start speaking, so a slow store is not worth waiting for
        when the client's own transcript is right there.
        """
        try:
            async with asyncio.timeout(self.settings.transcript_read_timeout_s):
                return await self._recorder.resolve_transcript(fallback)
        except TimeoutError:
            logger.warning(
                "session %s: the transcript store did not answer within %.2fs; using the "
                "client's transcript",
                self.session_id,
                self.settings.transcript_read_timeout_s,
            )
        except Exception:
            logger.exception("transcript resolution failed; using the client's transcript")
        if fallback and fallback.strip():
            return ResolvedTranscript(text=fallback, source="client")
        return ResolvedTranscript(text="", source="empty")

    async def _run_ask(
        self,
        ask_id: str,
        system_prompt: str,
        fallback: str | None,
        run: LlmRuntime,
        *,
        question: str | None = None,
        screen: _ScreenStage | None = None,
    ) -> None:
        """Answer one ask in one or two stages, and end it exactly once whatever happens.

        ``run`` is the answer configuration this ask was started with, taken once in ``on_ask``
        and passed down explicitly rather than read from the session. The configuration can
        change while this is running, and an ask that straddled two of them -- a new engine
        under the old timeouts, say -- would be a bug nobody could reproduce. It is a parameter
        rather than session state for the same reason: a superseded ask is cancelled, but
        cancellation is not instant, and a task re-reading the session would pick up the new
        configuration at its next await.

        Two requests go out together: a small, fast *pre-answer* -- two or three sentences the
        candidate can start saying within a couple of seconds -- and the answer proper. Both
        run as child tasks; this coroutine only decides and sends.

        The pre-answer's first line is a verdict on whether the answer proper is needed at
        all. Some turns do not need one -- a greeting, where the candidate is based, a notice
        period -- and on those the bridge *is* the answer, so the answer proper is cancelled
        and the ask ends right behind the bridge instead of under 2000 characters of essay the
        candidate has to skip past while talking.

        That is nearly free, and the ordering is what makes it so. The verdict is written
        before the pre-answer task finishes; nothing of the answer proper goes out until
        `show` is set; and `show` is only set here, after the decision. So when the answer
        proper is dropped, not one character of it was ever on the wire -- there is nothing to
        retract and no race to lose.

        When the verdict says otherwise -- or is missing, or not believable (see
        `_bridge_was_enough`) -- this behaves exactly as it did before: the answer's deltas are
        held until the bridge has finished and then released, so the candidate reads one region
        top to bottom instead of watching two answers race. Holding costs the answer nothing,
        its request was in flight the whole time, and the hold is bounded by
        ``answer_quick_total_timeout_s``.

        The pre-answer still cannot *fail* the ask and still never produces an ``answer_end``:
        there is exactly one, for this ask_id, on every path out of here.
        """
        assert run.answer_engine is not None  # on_ask refuses the ask when there is no engine
        screen = screen if screen is not None else _ScreenStage()
        route = _answer_route(
            run, from_screen=screen.requested, answer_fallback=self._answer_fallback
        )
        engine = route.engine

        # First, and before any request is built: the transcript is the one input both stages
        # need. Bounded and non-raising, so a slow or dead store costs a fraction of a second
        # and falls back rather than failing the ask.
        resolved = await self._resolve_transcript(fallback)
        # A typed question can be answered before anything is transcribed -- it says what to
        # answer by itself. The ask key cannot: it means "answer what was just said".
        if not resolved.usable and question is None:
            # Neither the server nor the client has anything to answer from. This is the gate
            # that replaces on_ask's old transcript check -- answering here would mean two
            # provider requests against an empty conversation.
            self._reject(
                ask_id,
                "no_transcript",
                "nothing has been transcribed for this session yet",
            )
            return
        transcript = self._clamp_transcript(resolved.text, system_prompt, run)

        quick = _QuickStage()
        primary = _PrimaryStage(route=route)
        #: `answer_start` has to be first on the wire; the pre-answer waits on this.
        started = asyncio.Event()
        #: Set only once the answer proper is known to be wanted. See `_run_primary`.
        show = asyncio.Event()

        if run.quick_answer_engine is not None:
            # Spawned before anything else is built: every millisecond spent before this line
            # is one the candidate spends in silence.
            quick.task = asyncio.create_task(
                self._run_quick(
                    ask_id,
                    system_prompt,
                    transcript,
                    quick,
                    started,
                    run,
                    question=question,
                    screen_coming=screen.image is not None,
                ),
                name=f"quick-{ask_id[:8]}",
            )
            self._quick = quick.task

        def start_primary() -> None:
            primary.task = asyncio.create_task(
                self._run_primary(
                    ask_id,
                    system_prompt,
                    transcript,
                    primary,
                    show,
                    run,
                    question=question,
                    screen=screen,
                ),
                name=f"primary-{ask_id[:8]}",
            )
            self._primary = primary.task

        # One after the other (see `between_stages`): started below, once the pre-answer is done.
        in_turn = self._between_stages is not None and quick.task is not None
        if not in_turn:
            start_primary()

        start: dict = {
            "type": "answer_start",
            "ask_id": ask_id,
            "model": getattr(engine, "model", None) or engine.description,
            "stage": "primary",
        }
        if run.quick_answer_engine is not None:
            quick_engine = run.quick_answer_engine
            # Which stage will speak first, so a client can lay out its answer region before
            # any text exists. Absent or "primary" is the single-stage behaviour.
            start["stage"] = "quick"
            start["quick_model"] = getattr(quick_engine, "model", None) or quick_engine.description

        reason = "stop"
        quick_only = False
        asked_at = datetime.now(UTC)
        try:
            await self._send_async(start)
            # Only now may the pre-answer send. Relying on `Queue.put` happening not to yield
            # when it has space is the kind of assumption a later edit breaks silently.
            started.set()

            # Blocks until the verdict is final, bounded by the pre-answer's own deadline.
            await self._settle_quick(quick, primary)
            quick_only = self._bridge_was_enough(quick, run)
            if in_turn and not quick_only:
                assert self._between_stages is not None
                await self._between_stages()
                start_primary()
            if quick_only:
                await self._abandon_primary(primary)
                logger.info(
                    "session %s: ask %s answered by the pre-answer alone (%d chars)",
                    self.session_id,
                    ask_id,
                    quick.produced,
                )
            else:
                show.set()
                await self._join(primary.task, "answer")
                # Whatever was held back while the decision was pending, in one frame.
                await self._flush_primary(ask_id, primary)
                # Deferred to here so they could be dropped above. `_send`, matching what the
                # inline version did: a diagnostic is not worth blocking an answer for.
                for frame in primary.frames:
                    self._send(frame)
                reason = primary.reason
        except asyncio.CancelledError:
            # A newer ask (or shutdown) took over. Both children go. `_send`, not
            # `_send_async`: awaiting anything while cancelled would just raise again, and
            # put_nowait cannot block. They are cancelled but not awaited here for the same
            # reason -- `on_ask` and `close` hold references and await them where that is
            # legal.
            for task in (quick.task, primary.task):
                if task is not None:
                    task.cancel()
            self._send({"type": "answer_end", "ask_id": ask_id, "reason": "superseded"})
            # Recorded here too, not just on the happy path: a superseded ask is how you find
            # out the candidate pressed the key again because the first answer was no use.
            # Synchronous by necessity -- awaiting anything while cancelled raises again.
            self._record_ask(
                ask_id,
                system_prompt,
                resolved,
                asked_at,
                "superseded",
                False,
                quick,
                primary,
                run,
                question=question,
                screen=screen,
            )
            raise
        except Exception:  # pragma: no cover - both children swallow their own failures
            # The backstop under the headline invariant. Both stages report their troubles on
            # their own objects, so reaching here means a bug in the orchestration itself --
            # which still must not be the thing that leaves "thinking..." on screen forever.
            logger.exception(
                "session %s: ask %s could not be orchestrated", self.session_id, ask_id
            )
            for task in (quick.task, primary.task):
                if task is not None:
                    task.cancel()
                    await self._join(task, "stage")
            reason, quick_only = "error", False
            self._send(
                {
                    "type": "error",
                    "code": "answer_failed",
                    "message": "generating an answer failed",
                }
            )

        end: dict = {"type": "answer_end", "ask_id": ask_id, "reason": reason}
        if quick_only:
            # The one case where `stop` does not mean "that was the end of a full answer". Said
            # on the wire rather than left to be inferred; see AnswerEnd in the protocol.
            end["quick_only"] = True
        await self._send_async(end)
        self._record_ask(
            ask_id,
            system_prompt,
            resolved,
            asked_at,
            reason,
            quick_only,
            quick,
            primary,
            run,
            question=question,
            screen=screen,
        )

    def _record_ask(
        self,
        ask_id: str,
        system_prompt: str,
        resolved: ResolvedTranscript,
        asked_at: datetime,
        reason: str,
        quick_only: bool,
        quick: _QuickStage,
        primary: _PrimaryStage,
        run: LlmRuntime,
        *,
        question: str | None = None,
        screen: _ScreenStage | None = None,
    ) -> None:
        """Hand a finished ask to persistence. Synchronous and fire-and-forget.

        It has to be: one of its two callers is the ``CancelledError`` handler above, which
        cannot await anything. So this builds the record and enqueues it, and a full queue
        drops it with a log rather than holding up a cancellation.

        Both stages are recorded whatever happened to them, including a primary that was
        abandoned before anything of it reached the screen -- that one with ``shown=False``,
        which is the only way to tell afterwards whether dropping it was the right call.
        """
        if not self._recorder.enabled:
            return
        stages: list[StageRecord] = []
        if quick.task is not None:
            stages.append(
                StageRecord(
                    stage="quick",
                    system_prompt=compose_system_prompt(
                        system_prompt,
                        self._quick_contract(run.settings),
                        brief=run.settings.answer_brief,
                    ),
                    started_at=quick.started_at or asked_at,
                    shown=True,
                    model=quick.model,
                    provider=run.settings.answer_quick_provider,
                    text="".join(quick.text),
                    produced_chars=quick.produced,
                    received_chars=quick.received,
                    context_chars=run.settings.answer_quick_context_chars,
                    finish_reason=quick.finish_reason,
                    key_fingerprint=quick.key_fingerprint,
                    verdict=quick.verdict,
                    clean=quick.clean,
                    first_token_at=quick.first_token_at,
                    ended_at=quick.ended_at,
                    error_code=quick.error_code,
                    error_message=quick.error_message,
                )
            )
        if primary.task is not None:
            answer_prompt = compose_system_prompt(
                system_prompt,
                self._answer_contract(run.settings, primary.route),
                brief=run.settings.answer_brief,
            )
            by_fallback = primary.answered_by_fallback
            stages.append(
                StageRecord(
                    stage="primary",
                    system_prompt=answer_prompt,
                    started_at=primary.started_at or asked_at,
                    # Its own text was not the answer when the fallback's was.
                    shown=primary.shown and not by_fallback,
                    model=primary.model,
                    provider=primary.route.provider if primary.route else None,
                    text="".join(primary.text),
                    produced_chars=primary.produced,
                    finish_reason=primary.finish_reason,
                    key_fingerprint=primary.key_fingerprint,
                    reason=primary.attempt_reason if by_fallback else primary.reason,
                    first_token_at=primary.first_token_at,
                    ended_at=primary.ended_at,
                    error_code=primary.error_code,
                    error_message=primary.error_message,
                )
            )
            fallback = primary.fallback
            if fallback is not None:
                stages.append(
                    StageRecord(
                        stage="fallback",
                        system_prompt=answer_prompt,
                        started_at=fallback.started_at or asked_at,
                        shown=fallback.shown,
                        model=fallback.model,
                        provider=fallback.provider,
                        text="".join(fallback.text),
                        produced_chars=fallback.produced,
                        finish_reason=fallback.finish_reason,
                        key_fingerprint=fallback.key_fingerprint,
                        # The answer_end reason when it was the answer; otherwise how it ended.
                        reason=primary.reason if fallback.shown else fallback.reason,
                        fallback_why=fallback.why,
                        first_token_at=fallback.first_token_at,
                        ended_at=fallback.ended_at,
                        error_code=fallback.error_code,
                        error_message=fallback.error_message,
                    )
                )
        if screen is not None and screen.image is not None:
            # Only when a screenshot was announced. The image itself is never kept: what it
            # contributed is the text below, and a desktop screenshot is far more than this
            # record has any business holding.
            stages.append(
                StageRecord(
                    stage="screen",
                    system_prompt=run.settings.screen_prompt,
                    started_at=screen.started_at or asked_at,
                    shown=screen.used,
                    model=screen.model,
                    provider=run.settings.screen_provider,
                    text="".join(screen.text),
                    produced_chars=screen.produced,
                    context_chars=screen.context_chars,
                    finish_reason=screen.finish_reason,
                    key_fingerprint=screen.key_fingerprint,
                    reason=screen.reason or "superseded",
                    first_token_at=screen.first_token_at,
                    ended_at=screen.ended_at,
                    error_code=screen.error_code,
                    error_message=screen.error_message,
                )
            )
        # One of this method's two callers is the `CancelledError` handler in `_run_ask`, and
        # the other runs just after the terminal `answer_end`. An exception from either would
        # surface as a failed ask task over an already-answered ask.
        try:
            self._recorder.record_ask(
                AskRecord(
                    ask_id=ask_id,
                    role_prompt=system_prompt,
                    question=question,
                    started_at=asked_at,
                    ended_at=datetime.now(UTC),
                    end_reason=reason,
                    quick_only=quick_only,
                    transcript=resolved,
                    stages=tuple(stages),
                )
            )
        except Exception:
            logger.exception("session %s: could not record ask %s", self.session_id, ask_id)

    def _bridge_was_enough(self, quick: _QuickStage, run: LlmRuntime) -> bool:
        """True when the pre-answer said it was the whole answer, and is believable.

        Five ways the verdict is ignored, every one of them defaulting to running the answer
        proper, because that is the recoverable direction: a redundant essay costs some screen
        the candidate can skip past, a missing one costs the interview.

        * ``verdict is not True`` -- the model said MORE, or said nothing the parser
          recognised, or there is no pre-answer stage at all, in which case nothing ever writes
          the field and it stays None. One check covers all three;
        * ``not clean`` -- the stage failed, stalled, or ran out its own total timeout.
          Whatever is on screen stops mid-sentence, so it is not a complete answer whatever its
          first line claimed before it died;
        * ``finish_reason == "length"`` -- truncated at ``answer_quick_max_tokens``. The same
          argument, reached from the provider's own verdict rather than from an exception.
          ``!= "length"`` rather than ``== "stop"``, because several providers never send one
          at all and "silent about why it ended" is not truncation;
        * ``not produced`` -- a verdict and no text. There is nothing there to be complete, and
          the candidate would be left with an ask that ended having said nothing;
        * ``answer_quick_can_finish`` off -- the operator's valve for a model that over-claims.
          It governs whether the verdict is *honoured*, never whether it is asked for.
        """
        return (
            run.settings.answer_quick_can_finish
            and quick.verdict is True
            and quick.clean
            and quick.finish_reason != "length"
            and quick.produced > 0
        )

    async def _settle_quick(self, quick: _QuickStage, primary: _PrimaryStage) -> None:
        """Wait for the pre-answer's verdict, and for its text to stop arriving.

        Nothing can be decided until this returns, and that is the whole ordering argument:
        `_run_quick` writes the verdict before it finishes, so "the stage is done" is also
        "the verdict is final" -- no second channel, no event, no race.

        Bounded twice. `_run_quick` enforces ``answer_quick_total_timeout_s`` on itself, so a
        wedged provider cannot hold this open however it behaves. And if the answer proper
        finishes first while the bridge has not started speaking at all, the bridge has missed
        its moment: cut it short rather than keep the candidate in front of text the server
        already has. A bridge that is merely mid-sentence is left to finish the sentence --
        text already on screen that stops mid-word reads worse aloud than the second it takes
        to end it.

        "Started speaking" is `received`, not `produced`: the first few characters of a bridge
        sit inside the verdict parser before anything is sent, and a stage interrupted there
        would lose text it had already written.
        """
        task = quick.task
        if task is None or task.done():
            return
        if primary.task is None:
            # Stages one after the other: the answer proper waits for this one, not it for
            # the answer proper.
            await self._join(task, "pre-answer")
            return
        if primary.task is not None and not primary.task.done():
            await asyncio.wait({task, primary.task}, return_when=asyncio.FIRST_COMPLETED)
        if not task.done() and not quick.received:
            task.cancel()
        await self._join(task, "pre-answer")

    async def _abandon_primary(self, primary: _PrimaryStage) -> None:
        """Drop the answer proper: the pre-answer turned out to be the whole answer.

        Invisible rather than a retraction -- `show` was never set, so not one character of it
        reached the wire -- and its deferred `error`/`warning` frames go with it: a provider
        failure at 0.2s is not the candidate's problem on an ask the bridge has answered.

        Cancelled *and* awaited. A cancelled-but-unawaited task is still inside an httpx
        streaming response, which keeps a pooled connection and a provider-side generation
        alive behind an ask that is already over.
        """
        task = primary.task
        if task is None:
            return
        # Recorded as unshown before anything is cleared. This is the flag that makes
        # `answer_quick_can_finish` measurable: afterwards you can read the bridge that claimed
        # COMPLETE next to the answer that was thrown away, on real interviews, and find out
        # how often the verdict was right. Until now this text simply vanished -- generated,
        # billed for, and unexaminable.
        primary.shown = False
        task.cancel()
        await self._join(task, "answer")
        if primary.fallback is not None:
            primary.fallback.shown = False
        primary.frames.clear()

    async def _join(self, task: asyncio.Task, what: str) -> None:
        """Await a child that may have been cancelled, without swallowing *our* cancellation.

        `cancelling()` is non-zero only when *this* task has one pending -- a superseded ask,
        or shutdown -- in which case it has to propagate to the handler that sends `superseded`
        instead of being absorbed here. Otherwise the CancelledError is just the child
        acknowledging a cancel we asked for.
        """
        try:
            await task
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                raise
        except Exception:  # pragma: no cover - both children swallow their own failures
            logger.exception("session %s: %s raised on join", self.session_id, what)

    async def _flush_primary(self, ask_id: str, primary: _PrimaryStage) -> bool:
        """Send whatever the answer proper has buffered, as one frame. True if anything went.

        One message, newlines and all. The client splits on them itself, so a released hold
        still commits whole lines to scrollback, and one large frame is kinder to the outbound
        queue than forty small ones.
        """
        if not primary.buffer:
            return False
        text = "".join(primary.buffer)
        primary.buffer.clear()
        await self._send_async(
            {"type": "answer_delta", "ask_id": ask_id, "text": text, "stage": "primary"}
        )
        return True

    async def _run_primary(
        self,
        ask_id: str,
        system_prompt: str,
        transcript: str,
        primary: _PrimaryStage,
        show: asyncio.Event,
        run: LlmRuntime,
        *,
        question: str | None = None,
        screen: _ScreenStage | None = None,
    ) -> None:
        """Stream the answer proper into ``primary``, and tell nobody about it.

        Emits ``answer_delta`` frames tagged ``stage: "primary"`` and nothing else. Its outcome
        -- the ``answer_end`` reason, and any ``error`` or ``warning`` frame it wants sent -- is
        recorded on ``primary`` for the orchestrator to send once it knows whether this stage
        is being shown at all.

        Nothing goes out before ``show`` is set, which is a stronger gate than "the pre-answer
        has finished". Both tasks become runnable in the same loop iteration when the
        pre-answer ends, and the order they are resumed in is not ours to choose -- so a gate
        that read the pre-answer's state would let a flush win that race perhaps one ask in a
        hundred and show a line of an answer that was about to be thrown away. Only the
        orchestrator sets ``show``, and only after it has decided.

        Nothing is lost by holding: text produced before the decision stays in
        ``primary.buffer``, and the orchestrator drains it after setting ``show``.
        """
        assert primary.route is not None
        engine = primary.route.engine
        flush_every = run.settings.answer_delta_flush_ms / 1000
        last_flush = time.monotonic()

        async def flush() -> None:
            nonlocal last_flush
            # `last_flush` deliberately stays put while held: the first piece after the gate
            # opens then releases everything at once instead of waiting out another window.
            if not show.is_set():
                return
            if await self._flush_primary(ask_id, primary):
                last_flush = time.monotonic()

        # Composed here rather than inside the engine: the output contract is policy, not
        # transport, so every engine gets it -- and a test can see the prompt that was
        # actually sent instead of taking the guardrail on faith. Per ask rather than per
        # engine, so an edited contract applies to the next keypress with nothing rebuilt. The
        # pre-answer composes its own, from the same role prompt and its own setting; see
        # _run_quick.
        prompt = compose_system_prompt(
            system_prompt,
            self._answer_contract(run.settings, primary.route),
            brief=run.settings.answer_brief,
        )
        recording = self._recorder.enabled
        primary.model = getattr(engine, "model", None) or engine.description
        try:
            # First, and only here: the screenshot, read into text. The pre-answer is already
            # streaming by now and never waits for this; the time it takes comes out of the
            # hold behind the pre-answer before it costs the candidate anything.
            seen = await self._analyse_screen(ask_id, screen, transcript, run, question=question)
            primary.started_at = datetime.now(UTC)
            stream = self._stream_answer(
                ask_id,
                run,
                primary,
                prompt=prompt,
                transcript=transcript,
                question=question,
                screen=seen,
                # A screen ask with nothing read off the screen: say so next to the question,
                # or the screen-answer rules lead the model to describe a screen it never saw.
                note=SCREEN_UNREAD_NOTE
                if screen is not None and screen.requested and seen is None
                else None,
                recording=recording,
            )
            async with (
                asyncio.timeout(run.settings.answer_total_timeout_s),
                contextlib.aclosing(stream),
            ):
                async for piece in stream:
                    primary.buffer.append(piece)
                    # Coalesce: the provider emits a chunk per token, and one frame each would
                    # swamp the outbound queue. Break early on a newline so the client can
                    # commit whole lines to scrollback as they finish. (Before `show`, `flush`
                    # is a no-op, so this only queues.)
                    if "\n" in piece or time.monotonic() - last_flush >= flush_every:
                        await flush()
            await flush()
            answered = primary.fallback if primary.answered_by_fallback else primary
            assert answered is not None
            # The provider's own verdict, so a truncated answer does not look complete.
            primary.reason = answered.finish_reason or "stop"
            if not answered.produced:
                # A stream that ends having said nothing is the hardest failure to diagnose
                # from the outside: the candidate sees "thinking..." and then nothing at all.
                # Name it, and say the thing that actually fixes it. Deferred like the errors
                # below: an answer that was never going to be shown was not an empty answer.
                primary.reason = "empty"
                logger.warning(
                    "session %s: answer %s produced no text (finish_reason=%s)",
                    self.session_id,
                    ask_id,
                    answered.finish_reason,
                )
                primary.frames.append(
                    {
                        "type": "warning",
                        "code": "answer_empty",
                        "message": (
                            "the model returned no answer text. A reasoning model can spend a "
                            "whole answer thinking: set answer_reasoning_effort=low, clear or "
                            "raise answer_max_tokens if you have set one, or pick a different "
                            "answer_model -- all through PATCH /v1/config/llm."
                        ),
                    }
                )
        except asyncio.CancelledError:
            # Either a newer ask, or the pre-answer turned out to be the whole answer. Both
            # are the orchestrator's business: nothing to report and nothing to flush.
            raise
        except TimeoutError:
            # Keep whatever already arrived: half an answer still beats none.
            await flush()
            primary.reason = "timeout"
            logger.warning("session %s: answer %s timed out", self.session_id, ask_id)
        except AnswerError as exc:
            await flush()
            primary.reason = "stalled" if exc.code == "answer_stalled" else "error"
            # Each request's own error is already on its record (see _stream_answer); this
            # is the one the candidate is told about.
            primary.frames.append({"type": "error", "code": exc.code, "message": str(exc)})
        except Exception:
            await flush()
            primary.reason = "error"
            if primary.error_code is None and not primary.answered_by_fallback:
                primary.error_code = "answer_failed"
            logger.exception("session %s: answer %s failed", self.session_id, ask_id)
            primary.frames.append(
                {
                    "type": "error",
                    "code": "answer_failed",
                    "message": "generating an answer failed",
                }
            )
        finally:
            # Every path, cancellation included: the record wants to know when this stage
            # stopped even when the orchestrator threw its output away. Already set when the
            # fallback answered and this request was cancelled earlier.
            if primary.ended_at is None:
                primary.ended_at = datetime.now(UTC)

    async def _stream_answer(
        self,
        ask_id: str,
        run: LlmRuntime,
        primary: _PrimaryStage,
        *,
        prompt: str,
        transcript: str,
        question: str | None,
        screen: str | None,
        recording: bool,
        note: str | None = None,
    ) -> AsyncIterator[str]:
        """The answer proper's text, from its own provider or from the fallback.

        The answer's request goes out first. The fallback (``primary.route.fallback``) is
        started next to it when no text has arrived within ``answer_fallback_after_s``, and in
        its place when the request fails or ends having said nothing. Whichever speaks first
        is the answer and the other is cancelled. Once text is showing nothing switches: a
        failure after that is the answer's failure, exactly as without a fallback.

        Each request keeps its own record -- the answer proper's on ``primary``, the
        fallback's on ``primary.fallback`` -- so a session shows which provider was slow or
        failed, and in its own words.
        """
        route = primary.route
        assert route is not None
        engine = route.engine
        fallback_engine = route.fallback
        queue: asyncio.Queue[tuple[str, str, Any]] = asyncio.Queue()
        outcomes: dict[str, dict] = {"primary": {}, "fallback": {}}
        pumps: dict[str, asyncio.Task] = {}
        #: Requests whose last message (`end` or `error`) has been read off the queue.
        finished: set[str] = set()
        winner: str | None = None
        failures: list[BaseException] = []

        async def pump(name: str, source: AnswerEngine) -> None:
            # Every request ends with exactly one `end` or `error`, unless it is cancelled.
            text = transcript
            if name == "fallback":
                # The fallback's own size limit, which may be far smaller than the answer's
                # (see `answer_fallback_max_request_chars`).
                text = _fallback_transcript(
                    source, run.settings, prompt, transcript, question, screen, note
                )
            refitted = False
            while True:
                said = False
                try:
                    async for piece in source.stream(
                        system_prompt=prompt,
                        transcript=text,
                        question=question,
                        screen=screen,
                        note=note,
                        outcome=outcomes[name],
                    ):
                        said = True
                        queue.put_nowait((name, "piece", piece))
                    queue.put_nowait((name, "end", None))
                    return
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    smaller = None
                    if name == "fallback" and not said and not refitted:
                        # A refusal of the size comes back at once, so one more try with
                        # less costs the candidate next to nothing.
                        smaller = _refit(source, exc, prompt, text, question, screen, note)
                    if smaller is None:
                        queue.put_nowait((name, "error", exc))
                        return
                    text, refitted = smaller, True

        def start_fallback(why: str) -> None:
            assert fallback_engine is not None
            primary.fallback = _AnswerAttempt(
                why=why,
                provider=route.fallback_provider,
                model=getattr(fallback_engine, "model", None) or fallback_engine.description,
                started_at=datetime.now(UTC),
            )
            logger.warning(
                "session %s: answer %s %s; falling back to %s",
                self.session_id,
                ask_id,
                {
                    "slow": f"had no text after {run.settings.answer_fallback_after_s:.1f}s",
                    "error": f"failed ({primary.error_code}: {primary.error_message})",
                    "empty": "ended with no text",
                }[why],
                fallback_engine.description,
            )
            pumps["fallback"] = asyncio.create_task(
                pump("fallback", fallback_engine), name=f"fallback-{ask_id[:8]}"
            )

        def attempt(name: str) -> _PrimaryStage | _AnswerAttempt:
            if name == "primary":
                return primary
            assert primary.fallback is not None
            return primary.fallback

        def settle(name: str, kind: str, value: Any) -> str:
            """Record how one request ended, and return that in answer_end's vocabulary."""
            record = attempt(name)
            record.finish_reason = outcomes[name].get("finish_reason")
            record.key_fingerprint = outcomes[name].get("key_fingerprint")
            if kind == "error":
                record.error_code = (
                    value.code if isinstance(value, AnswerError) else "answer_failed"
                )
                record.error_message = str(value) or type(value).__name__
                return "stalled" if record.error_code == "answer_stalled" else "error"
            if not record.produced:
                return "empty"
            return record.finish_reason or "stop"

        def set_reason(name: str, reason: str) -> None:
            if name == "primary":
                primary.attempt_reason = reason
            elif primary.fallback is not None:
                primary.fallback.reason = reason

        pumps["primary"] = asyncio.create_task(pump("primary", engine), name=f"answer-{ask_id[:8]}")
        loop = asyncio.get_running_loop()
        deadline = loop.time() + run.settings.answer_fallback_after_s
        try:
            while True:
                waiting = winner is None and fallback_engine is not None and "fallback" not in pumps
                try:
                    async with asyncio.timeout(
                        max(0.0, deadline - loop.time()) if waiting else None
                    ):
                        name, kind, value = await queue.get()
                except TimeoutError:
                    start_fallback("slow")
                    continue
                if winner is not None and name != winner:
                    continue  # what the cancelled request said on its way out
                record = attempt(name)
                if kind == "piece":
                    if winner is None:
                        winner = name
                        for other, task in pumps.items():
                            if other != name and other not in finished:
                                task.cancel()
                                set_reason(other, "overtaken")
                                attempt(other).ended_at = datetime.now(UTC)
                    if record.first_token_at is None:
                        # The number every latency claim in config.py rests on.
                        record.first_token_at = datetime.now(UTC)
                    record.produced += len(value)
                    if recording:
                        # Separate from `buffer`, which is drained as it flushes. Guarded so a
                        # server with no store does not accumulate a copy of every answer.
                        record.text.append(value)
                    yield value
                    continue

                finished.add(name)
                reason = settle(name, kind, value)
                record.ended_at = datetime.now(UTC)
                set_reason(name, reason)
                if name == winner:
                    if kind == "error":
                        raise value
                    return
                # This request ended without saying anything.
                if kind == "error":
                    failures.append(value)
                if name == "primary" and fallback_engine is not None and "fallback" not in pumps:
                    start_fallback("error" if kind == "error" else "empty")
                    continue
                if set(pumps) - finished:
                    continue  # the other one may still answer
                if failures:
                    raise _combined_failure(failures)
                return
        finally:
            live = [task for task in pumps.values() if not task.done()]
            for task in live:
                task.cancel()
            if primary.fallback is not None:
                primary.fallback.shown = winner == "fallback"
                if primary.fallback.reason is None:
                    primary.fallback.reason = "cancelled"
                if primary.fallback.ended_at is None:
                    primary.fallback.ended_at = datetime.now(UTC)
            for name in set(pumps) - finished:
                # Which key it was on, even though it never finished.
                attempt(name).key_fingerprint = outcomes[name].get("key_fingerprint")
            if live:
                # Not suppressed: if this task is cancelled while waiting, that still stands.
                await asyncio.wait(live)

    async def _analyse_screen(
        self,
        ask_id: str,
        screen: _ScreenStage | None,
        transcript: str,
        run: LlmRuntime,
        *,
        question: str | None = None,
    ) -> str | None:
        """What is on the candidate's screen, as text for the answer proper -- or None.

        ``question`` is what the candidate typed, if anything: it tells the vision model what on
        the screen matters, which an empty transcript cannot.

        **Cannot raise, except to be cancelled.** Like the pre-answer, this is a bonus: no
        screenshot, a slow or failing vision model and a screen with nothing about the
        interview on it all mean the answer is written from the transcript alone, which is how
        it was written before screenshots existed. So every failure is logged and recorded on
        ``screen``, and none reaches the candidate.

        Two waits, each bounded: for the screenshot to arrive (``screen_wait_s``; the client
        sends it just after the ask) and for the vision model to read it (``screen_timeout_s``).
        """
        engine = run.screen_engine
        if screen is None or screen.image is None or engine is None:
            return None
        settings = run.settings
        # Several screenshots are a bigger upload: the wait grows with the count the ask said.
        wait_s = settings.screen_wait_s * screen_scale(screen.count)
        try:
            try:
                async with asyncio.timeout(wait_s):
                    images = await screen.image
            except TimeoutError:
                images = None
                logger.warning(
                    "session %s: no screenshot for ask %s within %.1fs; answering without it",
                    self.session_id,
                    ask_id,
                    wait_s,
                )
            if not images:
                screen.reason = "no_image"
                return None
            screen.count = len(images)
            screen.captured_at = datetime.now(UTC)

            # What the conversation says the screen is for: the whole recent tail when
            # `screen_context_chars` asks for it, otherwise the interviewer's latest lines.
            context = None
            if settings.screen_context_chars > 0 and transcript.strip():
                context = recent_transcript(transcript, max_chars=settings.screen_context_chars)
            elif settings.screen_interviewer_chars > 0:
                context = interviewer_lines(transcript, max_chars=settings.screen_interviewer_chars)
            if context:
                screen.context_chars = len(context)
            outcome: dict = {}
            screen.model = getattr(engine, "model", None) or engine.description
            screen.started_at = datetime.now(UTC)
            # One read for all of them, so the model can join a diagram or a file that runs
            # across screenshots -- given the time and the room to copy each one.
            timeout_s = settings.screen_timeout_s * screen_scale(screen.count)
            max_tokens = None
            if screen.count > 1 and settings.screen_max_tokens:
                max_tokens = min(
                    settings.screen_max_tokens * screen.count,
                    max(SCREEN_READ_MAX_TOKENS, settings.screen_max_tokens),
                )
            try:
                async with asyncio.timeout(timeout_s):
                    async for piece in engine.read_image(
                        system_prompt=settings.screen_prompt,
                        images=images,
                        context=context,
                        question=question,
                        max_tokens=max_tokens,
                        outcome=outcome,
                    ):
                        if screen.first_token_at is None:
                            screen.first_token_at = datetime.now(UTC)
                        screen.produced += len(piece)
                        screen.text.append(piece)
                screen.reason = "stop"
            except TimeoutError:
                # Keep what arrived: the start of a problem statement still beats none of it.
                screen.reason = "timeout"
                logger.warning(
                    "session %s: screen analysis for ask %s timed out after %.1fs",
                    self.session_id,
                    ask_id,
                    timeout_s,
                )
            finally:
                screen.finish_reason = outcome.get("finish_reason")
                screen.key_fingerprint = outcome.get("key_fingerprint")
        except asyncio.CancelledError:
            screen.reason = "superseded"
            raise
        except AnswerError as exc:
            screen.reason = "error"
            screen.error_code = exc.code
            screen.error_message = str(exc)
            logger.warning(
                "session %s: screen analysis for ask %s failed (%s): %s",
                self.session_id,
                ask_id,
                exc.code,
                exc,
            )
            return None
        except Exception as exc:
            screen.reason = "error"
            screen.error_code = "screen_failed"
            screen.error_message = str(exc) or type(exc).__name__
            logger.exception(
                "session %s: screen analysis for ask %s failed", self.session_id, ask_id
            )
            return None
        finally:
            screen.ended_at = datetime.now(UTC)

        text = screen_text("".join(screen.text))
        if text is None:
            if screen.reason == "stop":
                screen.reason = "nothing"
            return None
        screen.used = True
        logger.info(
            "session %s: screen for ask %s read in %.1fs (%d screenshots, %d chars)",
            self.session_id,
            ask_id,
            (screen.ended_at - screen.started_at).total_seconds() if screen.started_at else 0.0,
            screen.count,
            len(text),
        )
        if settings.screen_in_transcript and screen.reason == "stop":
            # Into the transcript, where the next asks will see it. A whole reading only: one
            # cut off by the timeout is good enough for this answer, not to keep. Off the
            # answer's path -- the write is a Redis round trip this answer need not wait for.
            self._spawn_screen_turn(text, screen.captured_at or screen.started_at)
        if screen.count > 1:
            # Under "What is on my screen right now:" in the answer's prompt, which one
            # screenshot is; several were taken over the moments before the ask.
            return f"{SCREEN_SEVERAL_NOTE.format(count=screen.count)}\n\n{text}"
        return text

    def _spawn_screen_turn(self, text: str, at: datetime | None) -> None:
        async def store() -> None:
            try:
                await self._recorder.append_screen(text, at=at or datetime.now(UTC))
            except Exception:
                logger.exception(
                    "session %s: could not keep the screen reading in the transcript",
                    self.session_id,
                )

        task = asyncio.create_task(store(), name="screen-turn")
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    def _answer_contract(self, settings: LlmSettings, route: _AnswerRoute | None) -> str:
        """The output contract an ask's answer proper is written under: the screen contract for
        a screen ask, else the session's own if it was started with a prompt set, else the
        server's."""
        if route is not None and route.from_screen:
            return settings.screen_answer_output_contract
        if self._contracts is not None:
            return self._contracts.answer
        return settings.answer_output_contract

    def _quick_contract(self, settings: LlmSettings) -> str:
        """The pre-answer's output contract: the session's own, else the server's."""
        if self._contracts is not None:
            return self._contracts.quick
        return settings.answer_quick_output_contract

    async def _run_quick(
        self,
        ask_id: str,
        system_prompt: str,
        transcript: str,
        quick: _QuickStage,
        started: asyncio.Event,
        run: LlmRuntime,
        *,
        question: str | None = None,
        screen_coming: bool = False,
    ) -> None:
        """Stream the pre-answer: the bridge the candidate starts speaking on.

        Emits nothing but ``answer_delta`` frames tagged ``stage: "quick"``. No
        ``answer_start``, no ``answer_end``, no ``error``, no ``warning`` -- the one
        ``answer_end`` for this ask belongs to `_run_ask`, and a failure here must have
        exactly one visible consequence: the answer arrives on its own, as it did before this
        stage existed. So every failure is logged and swallowed, and only ``CancelledError``
        leaves this coroutine.

        Its one upward report is the verdict on its first line, written to ``quick`` -- data
        rather than a frame, and one that fails safe by staying ``None``. The verdict line
        itself is stripped here and never reaches the client.
        """
        engine = run.quick_answer_engine
        assert engine is not None  # only started when there is one
        flush_every = run.settings.answer_delta_flush_ms / 1000
        buffer: list[str] = []
        prefix = ""
        decided = False
        last_flush = time.monotonic()
        outcome: dict = {}

        async def flush() -> None:
            nonlocal last_flush
            if not buffer:
                return
            # `answer_start` goes out first, always. Waited on here rather than before the
            # request, so the provider round trip overlaps with it.
            await started.wait()
            text = "".join(buffer)
            buffer.clear()
            last_flush = time.monotonic()
            # Counted once it is on its way out, because this is what `_settle_quick` and
            # `_bridge_was_enough` read: a stage that claimed to be a complete answer and
            # emitted nothing is not one, and that falls out of counting *sent* characters.
            quick.produced += len(text)
            if self._recorder.enabled:
                quick.text.append(text)
            await self._send_async(
                {"type": "answer_delta", "ask_id": ask_id, "text": text, "stage": "quick"}
            )

        def decide(*, final: bool = False) -> None:
            """Settle the verdict if the first line allows it, routing what is left to text."""
            nonlocal prefix, decided
            verdict = take_quick_verdict(prefix, final=final)
            if verdict is None:
                return  # the first line is still arriving; hold these few bytes
            decided = True
            # Written here, inside the stream loop, which is the whole basis of the design:
            # the verdict is settled before the first bridge character is sent, let alone
            # before this task finishes -- so "the stage is done" already means "the decision
            # is in", with no second channel and no race.
            quick.verdict = verdict.complete
            prefix = ""
            if verdict.text:
                buffer.append(verdict.text)

        def take(piece: str) -> None:
            nonlocal prefix
            if quick.first_token_at is None:
                quick.first_token_at = datetime.now(UTC)
            quick.received += len(piece)
            if decided:
                buffer.append(piece)
                return
            prefix += piece
            decide()

        prompt = compose_system_prompt(
            system_prompt,
            self._quick_contract(run.settings),
            brief=run.settings.answer_brief,
        )
        # The bridge answers the last turn, so it is sent the tail rather than the interview:
        # every character here is paid for in time to first token. See recent_transcript.
        recent = recent_transcript(transcript, max_chars=run.settings.answer_quick_context_chars)
        quick.started_at = datetime.now(UTC)
        quick.model = getattr(engine, "model", None) or engine.description
        try:
            async with asyncio.timeout(run.settings.answer_quick_total_timeout_s):
                async for piece in engine.stream(
                    system_prompt=prompt,
                    transcript=recent,
                    question=question,
                    # Next to the question, where the small model obeys it: no numbers or
                    # invented names in an opening, and -- when a screenshot is on its way to
                    # the answer proper, which this stage never sees -- no guessing at it.
                    note=quick_note(screen_coming=screen_coming),
                    outcome=outcome,
                ):
                    take(piece)
                    if "\n" in piece or time.monotonic() - last_flush >= flush_every:
                        await flush()
                if not decided:
                    decide(final=True)
                await flush()
            quick.finish_reason = outcome.get("finish_reason")
            quick.key_fingerprint = outcome.get("key_fingerprint")
            # Only here: the one path where the stream ran to its end without raising, which
            # is what makes the verdict believable.
            quick.clean = True
            if quick.finish_reason == "length":
                # Not shown to the candidate -- the full answer is seconds away and says the
                # same thing properly -- but it is the signal that the cap is too snug, and it
                # is also why this bridge cannot end the ask however complete it claimed to be.
                logger.info(
                    "session %s: pre-answer %s hit answer_quick_max_tokens",
                    self.session_id,
                    ask_id,
                )
            elif not quick.produced:
                logger.info(
                    "session %s: pre-answer %s produced no text (finish_reason=%s)",
                    self.session_id,
                    ask_id,
                    quick.finish_reason,
                )
        except asyncio.CancelledError:
            raise
        except TimeoutError:
            if not decided:
                decide(final=True)
            await flush()
            logger.info(
                "session %s: pre-answer %s gave up after %.1fs; the answer is on its own",
                self.session_id,
                ask_id,
                run.settings.answer_quick_total_timeout_s,
            )
        except AnswerError as exc:
            if not decided:
                decide(final=True)
            await flush()
            quick.error_code = exc.code
            quick.error_message = str(exc)
            # Logged, not sent. An auth or model error here is an operator problem, and
            # /healthz advertises this engine so it is discoverable before an interview
            # rather than during one -- whereas a red line on screen mid-question would cost
            # more than the bridge is worth.
            logger.warning(
                "session %s: pre-answer %s failed (%s): %s",
                self.session_id,
                ask_id,
                exc.code,
                exc,
            )
        except Exception as exc:
            if not decided:
                decide(final=True)
            await flush()
            quick.error_code = "answer_failed"
            quick.error_message = str(exc) or type(exc).__name__
            logger.exception("session %s: pre-answer %s failed", self.session_id, ask_id)
        finally:
            quick.ended_at = datetime.now(UTC)

    # ------------------------------------------------------------------ watchdog

    def audio_summary(self) -> dict | None:
        """Per source, how much audio arrived against wall time (see audio_health.py)."""
        summary = {
            SOURCE_NAMES.get(source, str(source)): state.clock.summary()
            for source, state in self._sources.items()
        }
        summary = {name: value for name, value in summary.items() if value is not None}
        return summary or None

    def _check_audio_rate(self, state: SourceState, now: float) -> None:
        """Log a window in which the client delivered noticeably less audio than time passed."""
        ratios = state.clock.tick(now)
        if ratios is None or ratios[0] >= SLOW_RATIO:
            return
        received, clock = ratios
        logger.warning(
            "session %s: %s delivered %.0f%% of real time over the last %.0fs (%s) -- "
            "words are missing from its transcript",
            self.session_id,
            SOURCE_NAMES.get(state.source, state.source),
            received * 100,
            state.clock.window_s,
            "frames dropped on the way"
            if clock - received > 0.05
            else "the client's audio clock is running slow",
        )

    async def _watchdog(self) -> None:
        """Force-flush a source that stopped sending, so the last sentence is never lost."""
        idle = self.settings.idle_flush_ms / 1000
        while True:
            await asyncio.sleep(_WATCHDOG_INTERVAL)
            if self._closing:
                return
            now = time.monotonic()
            for state in self._sources.values():
                self._check_audio_rate(state, now)
                if not state.last_frame_at or not state.segmenter.in_speech:
                    continue
                if now - state.last_frame_at >= idle:
                    logger.debug("source %s: idle, force-flushing", state.source)
                    utterance = state.segmenter.flush("idle")
                    if utterance is not None:
                        self._enqueue(state, utterance)
