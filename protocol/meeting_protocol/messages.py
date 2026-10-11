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


class Warning_(TypedDict):
    type: Literal["warning"]
    code: str
    message: str
    source: NotRequired[int | None]


class Error(TypedDict):
    type: Literal["error"]
    code: str
    message: str


ClientMessage = Hello | Flush | SourceRestart | Bye
ServerMessage = Loading | Ready | Transcript | Warning_ | Error
