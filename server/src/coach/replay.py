"""One replayed ask: what a live session would have answered at this point of the interview.

The coach does not re-implement answering. It builds a real :class:`session.Session` -- no
socket, no audio -- and presses the ask key on it, so a replay goes through the same prompt
assembly, the same pre-answer and answer stages, the same verdict short-circuit, models and
key rotation as a candidate's ask in a live interview. That is the point of the feature: a
prompt set graded here is graded on the pipeline it will actually run on. The one part left
out is the fallback answer, which races a slow answer with another model: see `replay_ask`.

What comes back is read off the ask's own record (``Session`` hands every finished ask to its
recorder): the pre-answer's text and verdict, the answer's text, which models answered and how
fast. The text is also streamed out as it arrives, for the live view.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from answers import AnswerEngine, AnswerError, build_quick_answer_engine, recent_transcript
from coach.llm import FallbackShare
from config import Settings
from meeting_protocol import SOURCE_MIC
from runtime import LlmRuntime, LlmRuntimeHolder
from session import PromptContracts, Session
from store.persistence import NullRecorder
from store.records import AskRecord

#: Called with ``(stage, text)`` for each piece of an answer as it streams: ``"quick"`` for the
#: pre-answer, ``"primary"`` for the answer proper.
OnDelta = Callable[[str, str], Awaitable[None] | None]


class _NoTranscriber:
    """A session needs a transcriber to exist; a replay never sends it audio."""

    description = "none (coach replay)"

    async def transcribe(self, audio, *, language=None, prompt=None):  # pragma: no cover
        raise RuntimeError("a coach replay has no audio to transcribe")


class _CaptureRecorder(NullRecorder):
    """Resolves the transcript the way a session without a store does -- the one the ask
    carried -- and keeps the finished ask instead of writing it anywhere."""

    #: The session only builds an ask record, and keeps each stage's text, for an enabled one.
    enabled = True

    def __init__(self) -> None:
        self.record: AskRecord | None = None

    def record_ask(self, record: AskRecord) -> None:
        self.record = record


class QuickShare(FallbackShare):
    """The pre-answer's keys as the coach's replays see them: none past the coach's share of
    a key's day, so a run leaves live interviews the rest (see `coach_quick_share`)."""

    def acquire(self, exclude: frozenset[str] = frozenset(), *, model=None, order=None):
        lease = super().acquire(exclude, model=model, order=order)
        if lease is None and any(fp not in exclude for fp in self.pool.fingerprints):
            cap, limit = self.cap(), self.limit()
            raise AnswerError(
                "coach_share",
                f"the coach has used its share of {self.model} today ({cap} of each key's "
                f"{limit} requests); the rest is kept for live interviews",
            )
        return lease


def coach_quick_engine(run: LlmRuntime, share: float) -> AnswerEngine | None:
    """A pre-answer engine for replays that keeps to ``share`` of each key's day, and tries
    every key (no candidate is waiting on a replay). None means use the live one as it is."""
    settings = run.settings
    provider = settings.answer_quick_provider
    pool = run.pools.get(provider)
    if share >= 1 or pool is None or run.quick_answer_engine is None:
        return None
    _, _, model = settings.answer_quick_provider_config()
    if not model:
        return None
    keys = QuickShare(pool, model, share=share)
    return build_quick_answer_engine(
        settings.model_copy(update={"answer_quick_key_attempts": len(pool)}),
        pools={provider: keys},  # type: ignore[dict-item]
    )


class _WithQuick:
    """The runtime holder as a session sees it, with the replay's own pre-answer engine."""

    def __init__(self, inner: LlmRuntimeHolder, quick: AnswerEngine) -> None:
        self._inner = inner
        self._quick = quick

    def current(self) -> LlmRuntime:
        return dataclasses.replace(self._inner.current(), quick_answer_engine=self._quick)


@dataclass(slots=True)
class Replay:
    """What the session said, and how."""

    quick: str = ""
    primary: str = ""
    #: The pre-answer's verdict: True for COMPLETE (the bridge was the whole answer), False for
    #: MORE, None when it gave none.
    verdict: bool | None = None
    #: The answer proper was dropped because the pre-answer said it was enough.
    quick_only: bool = False
    end_reason: str = ""
    quick_model: str | None = None
    primary_model: str | None = None
    #: Milliseconds from the ask to the first visible text, and to the end. With stages one
    #: after the other (`between_stages`), the end includes the wait between them.
    first_text_ms: int | None = None
    total_ms: int = 0
    error: str | None = None
    #: The provider's stable code for ``error`` (``answer_rate_limited``...), when the failure
    #: was the provider's rather than an answer that came out empty.
    error_code: str | None = None
    #: Why the pre-answer came back empty, when it failed rather than had nothing to say: a
    #: live session drops a failed pre-answer silently, a replay retries it (see the runner).
    quick_error: str | None = None
    quick_error_code: str | None = None
    #: The transcript the ask was sent, after the session's own trimming.
    context_chars: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def spoken(self) -> str:
        """What the candidate would have said: the bridge, then the answer if there was one."""
        if self.quick_only or not self.primary.strip():
            return self.quick.strip()
        return f"{self.quick.strip()}\n\n{self.primary.strip()}".strip()

    def to_json(self) -> dict:
        return {
            "quick": self.quick,
            "primary": self.primary,
            "verdict": self.verdict,
            "quick_only": self.quick_only,
            "end_reason": self.end_reason,
            "quick_model": self.quick_model,
            "primary_model": self.primary_model,
            "first_text_ms": self.first_text_ms,
            "total_ms": self.total_ms,
            "error": self.error,
            "error_code": self.error_code,
            "quick_error": self.quick_error,
            "quick_error_code": self.quick_error_code,
        }


async def replay_ask(
    llm: LlmRuntimeHolder,
    settings: Settings,
    *,
    contracts: PromptContracts,
    profile: str,
    transcript: str,
    on_delta: OnDelta | None = None,
    quick_engine: AnswerEngine | None = None,
    between_stages: Callable[[], Awaitable[None]] | None = None,
) -> Replay:
    """Ask once, at the end of ``transcript``, under ``contracts``, and wait for the answer.
    ``quick_engine`` replaces the live pre-answer engine (see `coach_quick_engine`).
    ``between_stages``, when given, makes the session ask the answer proper only after the
    pre-answer has finished, awaiting it in between, instead of both at once."""
    if quick_engine is not None:
        llm = _WithQuick(llm, quick_engine)  # type: ignore[assignment]
    recorder = _CaptureRecorder()
    session = Session(
        session_id=f"coach-{uuid.uuid4()}",
        settings=settings,
        transcriber=_NoTranscriber(),  # type: ignore[arg-type]
        sources=[SOURCE_MIC],
        llm=llm,
        recorder=recorder,
        contracts=contracts,
        # No fallback answer. A replay is judged on what the answer proper says under the
        # prompts being tested, and no candidate is waiting on it, so a slow answer is simply
        # waited for. The fallback (Groq's gpt-oss-120b by default) would answer instead, from a
        # different model -- or, on Groq's free tier, refuse any ask over 8,000 tokens a minute.
        answer_fallback=False,
        between_stages=between_stages,
    )
    run = llm.current()
    # A live ask is sent the last `ask_context_chars` of the conversation, whole turns at a
    # time; the session trims again, but the client-transcript size gate comes first.
    context = recent_transcript(transcript, max_chars=run.settings.ask_context_chars)
    result = Replay(context_chars=len(context))
    started = time.monotonic()
    ask_id = f"coach-{uuid.uuid4().hex[:8]}"

    async def pump() -> None:
        # The queue is bounded: a session blocks when nobody reads it.
        while True:
            frame = await session.out.get()
            if frame.get("type") == "answer_delta" and frame.get("ask_id") == ask_id:
                if result.first_text_ms is None:
                    result.first_text_ms = int((time.monotonic() - started) * 1000)
                if on_delta is not None:
                    maybe = on_delta(frame.get("stage", "primary"), frame.get("text", ""))
                    if maybe is not None:
                        await maybe
            elif frame.get("type") == "answer_end" and frame.get("ask_id") == ask_id:
                result.end_reason = frame.get("reason", "")
                result.quick_only = bool(frame.get("quick_only"))
                if frame.get("message"):
                    result.error = frame["message"]
            elif frame.get("type") == "error" and frame.get("ask_id") == ask_id:
                result.error = frame.get("message") or frame.get("code")
                result.error_code = result.error_code or frame.get("code")

    reader = asyncio.create_task(pump(), name=f"coach-replay-{ask_id}")
    try:
        session.on_ask(
            {"type": "ask", "ask_id": ask_id, "system_prompt": profile, "transcript": context}
        )
        if session._ask is not None:
            await session._ask
        # Let the reader take what the ask left on the queue.
        while not session.out.empty():
            await asyncio.sleep(0)
    finally:
        reader.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await reader
        await session.close(drain_timeout=0.5)
    result.total_ms = int((time.monotonic() - started) * 1000)

    record = recorder.record
    if record is not None:
        result.end_reason = result.end_reason or record.end_reason
        result.quick_only = record.quick_only
        for stage in record.stages:
            if stage.stage == "quick":
                result.quick = stage.text
                result.verdict = stage.verdict
                result.quick_model = stage.model
                if not stage.text.strip() and (stage.error_code or stage.clean is False):
                    # An error, or the stage's time limit (which leaves no code, only a
                    # stream that never ran to its end).
                    result.quick_error_code = stage.error_code or "answer_timeout"
                    result.quick_error = stage.error_message or (
                        stage.error_code or "the pre-answer timed out"
                    )
            elif stage.stage in ("primary", "fallback") and stage.shown:
                result.primary = stage.text
                result.primary_model = stage.model
            if stage.error_code and stage.stage != "quick":
                result.error = result.error or stage.error_message or stage.error_code
                result.error_code = result.error_code or stage.error_code
    if not result.spoken and result.error is None:
        result.error = f"no answer ({result.end_reason or 'unknown'})"
    return result
