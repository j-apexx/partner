"""Text (JSON) control and result messages.

Typed dicts rather than pydantic models so this package stays dependency-free and the client
does not have to pull pydantic in just to read a transcript.
"""

from __future__ import annotations

from typing import Literal, NotRequired, TypedDict

# ---------------------------------------------------------------- client -> server


class Hello(TypedDict):
    type: Literal["hello"]
    session_id: str
    sample_rate: int
    sources: list[int]
    language: NotRequired[str | None]
    t0_epoch_ms: NotRequired[int]
    client: NotRequired[str]


class Flush(TypedDict):
    """Force-close the in-progress utterance on a source (e.g. the user hit a key)."""

    type: Literal["flush"]
    source: NotRequired[int | None]


class SourceRestart(TypedDict):
    """A capture device was reopened; ``sample_index`` restarts at 0 for this source."""

    type: Literal["source_restart"]
    source: int
    reason: NotRequired[str]


class Ask(TypedDict):
    """ "What should I say?" -- answer the interview from the transcript so far.

    The prompt and the transcript both travel per-ask. The server therefore holds no
    conversation state: an ask is unaffected by a reconnect (which builds a fresh session),
    and the client stays the single authority on what was said and what to do about it.
    """

    type: Literal["ask"]
    #: Correlates the answer stream. The client ignores messages for any other ask.
    ask_id: str
    system_prompt: str
    transcript: str


class Bye(TypedDict):
    type: Literal["bye"]


# ---------------------------------------------------------------- server -> client


class Loading(TypedDict):
    type: Literal["loading"]
    message: str


class Ready(TypedDict):
    type: Literal["ready"]
    session_id: str
    model: str
    device: str
    compute_type: str
    language: str | None
    #: Whether live captions are available on this session.
    partials: bool
    #: Human-readable caption engine description, or None when captions are off.
    captions: NotRequired[str | None]
    #: Human-readable answer engine description, or None when answers are off. Sent at
    #: connect time on purpose: the candidate has to learn the hotkey is dead before the
    #: moment they need it, not during.
    answers: NotRequired[str | None]


class Transcript(TypedDict):
    """A transcript line.

    A ``partial`` is provisional: it is superseded by the next message on the same source and
    identified by ``(source, start)``. Only a ``final`` carries ``seq``, which counts the
    finals emitted for that source -- a partial cannot know it, because the utterance it
    describes has not been counted yet.

    On a ``partial``, ``committed`` is the leading portion of ``text`` that two consecutive
    hypotheses agreed on; it is guaranteed to be a prefix of ``text`` and never to shrink or
    change for a given utterance. Render it as settled and the remainder as provisional.
    """

    type: Literal["partial", "final"]
    source: int
    text: str
    start: float
    end: float
    seq: NotRequired[int]
    reason: NotRequired[str]
    committed: NotRequired[str]


class AnswerStart(TypedDict):
    """An answer stream is beginning. Always followed by exactly one ``answer_end``."""

    type: Literal["answer_start"]
    ask_id: str
    model: NotRequired[str]


class AnswerDelta(TypedDict):
    """Incremental answer text: append it in arrival order. Never a rewrite.

    Deltas are coalesced server-side rather than sent per token, so one message carries
    whatever the provider produced in the last few tens of milliseconds.
    """

    type: Literal["answer_delta"]
    ask_id: str
    text: str


class AnswerEnd(TypedDict):
    """Sent exactly once per ask, on every path including every failure.

    Without that guarantee a client's "thinking" indicator would hang forever, which during
    a live interview is the worst available failure. ``reason`` is one of:

    ``stop`` (complete), ``length`` (hit the token cap, so the text is cut off mid-thought),
    ``empty`` (the stream ended having produced no text at all -- typically a reasoning model
    that spent its whole budget thinking), ``superseded`` (a newer ask replaced it),
    ``timeout``, ``stalled`` (the provider stopped mid-stream), ``error``, or ``unavailable``
    (no answer engine is configured on the server).

    Anything other than ``stop`` is worth showing the candidate: a truncated or missing
    answer is otherwise indistinguishable from a short one.
    """

    type: Literal["answer_end"]
    ask_id: str
    reason: str


class Warning_(TypedDict):
    type: Literal["warning"]
    code: str
    message: str
    source: NotRequired[int | None]


class Error(TypedDict):
    type: Literal["error"]
    code: str
    message: str


ClientMessage = Hello | Flush | SourceRestart | Ask | Bye
ServerMessage = (
    Loading | Ready | Transcript | AnswerStart | AnswerDelta | AnswerEnd | Warning_ | Error
)
