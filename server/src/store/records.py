"""The values that cross the boundary into persistence.

Plain frozen dataclasses, and deliberately so: nothing outside the ``store`` package imports
SQLAlchemy or redis-py. ``session.py`` builds these and hands them over, which is what keeps a
server with no stores configured from paying for any of this, and what lets the session tests
assert on what *would* have been written without a database anywhere near them.

Frozen because every one of these describes something that already happened.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

from transcript import Turn

#: Where the transcript an ask was answered from actually came from.
#:
#: ``server`` is the normal case once a store is configured. ``client`` means the fallback was
#: used -- persistence is off, the store was unreachable or slow, or this is a session the
#: server has never seen. ``empty`` means neither had anything, which is a rejected ask, and is
#: recorded so the rejection rate is visible rather than guessed at.
TranscriptSource = Literal["server", "client", "empty"]


@dataclass(frozen=True, slots=True)
class ResolvedTranscript:
    """What one ask will be answered from, and where it came from.

    ``text`` is already rendered -- speaker-labelled, turns merged, live partials appended --
    but **not** yet trimmed to a stage's context budget. Trimming is per-stage and happens
    later, because the bridge and the answer proper are sent different amounts.
    """

    text: str
    source: TranscriptSource
    #: How many stored turns went in, and the span they covered. The span is what makes an
    #: answer reproducible: replay turns `first..last` and you have what the model read.
    turns: int = 0
    first_turn_no: int | None = None
    last_turn_no: int | None = None
    #: Whether older turns were left out of `text` before it got here.
    omitted: bool = False
    #: The live captions folded in. They never become stored turns, so this is the only record
    #: that they existed -- and at ask time they are often the question itself.
    partials: tuple[Turn, ...] = ()

    @property
    def usable(self) -> bool:
        return bool(self.text.strip())


@dataclass(frozen=True, slots=True)
class TurnRecord:
    """One final utterance, already assigned its meeting-wide ``turn_no`` by Redis."""

    turn_no: int
    source: int
    text: str
    #: Offsets into this source's own audio timeline. Diagnostic only -- never an ordering key.
    start: float
    end: float
    #: The wire's per-source counter, which restarts at 0 on every reconnect.
    seq: int
    #: Why the segmenter cut here: silence | soft | max | flush | gap | idle.
    reason: str
    at: datetime


@dataclass(frozen=True, slots=True)
class DiscardRecord:
    """Something the pipeline deleted on purpose.

    ``text`` is optional because one of the four kinds has none: an overload drop happens
    before transcription, so only the event and its timing exist.
    """

    kind: Literal["echo", "hallucination", "prompt_echo", "overload"]
    source: int
    at: datetime
    text: str | None = None
    start: float | None = None
    end: float | None = None
    #: Whatever the rule that fired knows -- echo scores and the line matched, or whisper's
    #: no_speech_prob / avg_logprob / compression_ratio.
    detail: dict = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class StageRecord:
    """One of an ask's stages, as it finished.

    Several of these fields exist nowhere else in the system: the quick stage's ``verdict``,
    ``clean`` and ``received_chars`` are computed, acted on and dropped, surviving only in a log
    line. ``shown`` is false for a primary that ``_abandon_primary`` threw away -- text that was
    generated, billed for, and never seen.
    """

    #: `screen` is the screen analysis behind the answer proper: what the vision model read
    #: off the screenshot. Its `shown` says whether that text made it into the answer's prompt.
    #: `fallback` is the fallback answer's request, recorded whenever one was started; its
    #: `shown` says whether it was the answer the candidate saw.
    stage: Literal["quick", "primary", "screen", "fallback"]
    system_prompt: str
    started_at: datetime
    shown: bool
    provider: str | None = None
    model: str | None = None
    text: str = ""
    produced_chars: int = 0
    #: Quick only, and deliberately different from `produced_chars`: it counts what arrived,
    #: including what the verdict parser held back and stripped.
    received_chars: int | None = None
    #: How much transcript this stage was sent, when it was less than all of it. Quick only.
    context_chars: int | None = None
    #: The provider's own finish reason for this stage's stream.
    finish_reason: str | None = None
    #: Which of the provider's keys answered, as its fingerprint -- never the key. With several
    #: in rotation, "this ask failed" is usually a question about one key.
    key_fingerprint: str | None = None
    #: Primary only: the `answer_end` reason this stage produced.
    reason: str | None = None
    #: Quick only. True for COMPLETE, False for MORE, None when the bridge never said -- which
    #: is not an error.
    verdict: bool | None = None
    clean: bool | None = None
    first_token_at: datetime | None = None
    ended_at: datetime | None = None
    error_code: str | None = None
    #: The failure in the provider's own words, next to its stable code.
    error_message: str | None = None
    #: Fallback only: why it was started -- `slow`, `error` or `empty`.
    fallback_why: str | None = None


@dataclass(frozen=True, slots=True)
class AskRecord:
    """One press of the ask key, start to finish, with whatever its stages produced."""

    ask_id: str
    role_prompt: str
    started_at: datetime
    end_reason: str
    transcript: ResolvedTranscript
    ended_at: datetime | None = None
    quick_only: bool = False
    #: What the candidate typed in place of "What should I say?"; None for the ask key.
    question: str | None = None
    stages: tuple[StageRecord, ...] = ()
