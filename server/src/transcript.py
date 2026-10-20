"""The interview so far, as text for a language model.

The server accumulates this now, where it used to be the client's job alone. It receives every
final and every partial anyway, and keyed by the ``session_id`` from the hello -- which the
client mints once per process and re-sends on every reconnect -- a transcript kept here
*survives* the reconnect that used to wipe it.

This module is the rendering half, and it is deliberately pure: no store, no I/O, no clock.
Everything time-dependent (which partials are still live, which turns were dropped) is decided
by the caller and passed in, so the one thing that must not drift -- the exact text a model
sees -- is fully testable without Redis, Postgres or a running session.

**It must produce byte-identical output to the client's ``TranscriptBuffer.render``**
(``client_cli/src/transcript.py``). Both prompts and both output contracts were tuned against
that shape, and ``recent_transcript`` in ``answers.py`` trims it line by line on the assumption
that one line is one merged turn. ``test_transcript_render.py`` pins the two together with a
golden string; ``client_cli/tests/test_transcript.py`` holds the same literal from the other
side.

The live partial matters more than it looks. VAD hangover is 600ms and whisper-small takes
several seconds, so a question's accurate final lands ~4s after the interviewer stops talking.
The candidate presses the ask key well inside that window, which means at ask time the question
usually exists *only* as a caption partial. Drop it and the answer addresses the previous
question.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from meeting_protocol import SOURCE_LABELS

#: Marks a transcript that had its oldest turns dropped, so the model knows it is looking at
#: the tail of a longer conversation rather than the start of a short one.
#:
#: The same literal lives in the client, at `client_cli/src/transcript.py`, which trims for its
#: own reasons -- duplicated rather than shared because the two applications never import each
#: other (only `protocol` does), and a prompt convention is not wire format. Within the server
#: it is defined here and nowhere else; `answers.py` re-exports it under its older name.
OMISSION_MARKER = "[earlier conversation omitted]"


#: The source of a screen turn: what was read off the candidate's screen when they asked,
#: stored in the transcript at that point so later answers can see it (see
#: `StoreRecorder.append_screen`). Server-only and never an audio source, so it is not in the
#: protocol's SOURCE_LABELS, which the wire validates audio frames against.
SOURCE_SCREEN = 2

#: Rendered around a screen turn. A screen turn is many lines (code, a problem statement)
#: where every other turn is one, so it is fenced: the model can tell where it ends, and
#: `recent_transcript` keeps or drops it whole instead of cutting it in half.
SCREEN_TURN_START = "[My screen at this point:]"
SCREEN_TURN_END = "[End of screen]"


def label(source: int) -> str:
    """``"You"`` / ``"They"``, or ``srcN`` for a source this build does not know.

    Mirrors the client's `render.label`. Duplicated for the same reason as the marker above:
    the server cannot import the client, and an unknown source must render as *something*
    rather than raise -- a session can carry a source the server was never told about, since
    `Session.on_audio` creates state for one on demand.
    """
    if source == SOURCE_SCREEN:
        return "Screen"
    return SOURCE_LABELS.get(source, f"src{source}")


def render_screen_turn(text: str) -> list[str]:
    """A screen turn's lines: the fence, the text with blank lines dropped, the fence."""
    body = [line.rstrip() for line in text.strip().splitlines() if line.strip()]
    # A line that is the end fence would end the block early; the vision model has no reason
    # to write one, but this is the one string that must not appear inside.
    body = [line for line in body if line.strip() != SCREEN_TURN_END]
    return [SCREEN_TURN_START, *body, SCREEN_TURN_END]


@dataclass(frozen=True, slots=True)
class Turn:
    """One utterance: who said it and what they said.

    Frozen, because a turn is a record of something that already happened. No timestamp: the
    client's `Turn.at` exists only to expire a stale partial, which is a decision the caller
    makes before calling in here.
    """

    source: int
    text: str
    #: The meeting-wide append sequence, when this turn came from the store. ``None`` for a
    #: live partial, which has not been counted and may never be.
    turn_no: int | None = None


def render_transcript(
    turns: Sequence[Turn],
    partials: Sequence[Turn] = (),
    *,
    omitted: bool = False,
) -> str:
    """Speaker-labelled text, consecutive turns by one speaker merged into a paragraph.

    ``turns`` must already be in **arrival order** -- the order the finals were emitted in, which
    is what `turn_no` counts. Never sort by an audio timestamp on the way in here: the two
    sources have independent sample timelines, both restart at 0 when a capture device is
    reopened, and `source_restart` resets them again, so cross-source timestamps are not
    comparable. The client reached the same conclusion for the same reason.

    ``partials`` are the in-flight utterances, rendered last and flagged: they are the most
    recent thing said and the least certain. The caller decides which are still live (the
    client's rule is a TTL of 8s on arrival) and in what order; they are emitted as given.

    A screen turn (``SOURCE_SCREEN``) is rendered where it was stored, between the spoken turns
    around it, as a fenced block of lines rather than one labelled line -- see
    `render_screen_turn`. It also ends the paragraph before it, so the same speaker on either
    side of a screen reading stays two paragraphs.

    ``omitted`` puts the omission marker on the first line, for a transcript whose oldest turns
    were dropped before it got here. Exactly one marker is ever emitted, and only at the top --
    `recent_transcript` relies on that when it trims further.
    """
    lines: list[str] = [OMISSION_MARKER] if omitted else []

    merged: list[Turn] = []
    for turn in turns:
        text = turn.text.strip()
        if not text:
            # An empty final is not a turn. The client drops these on the way in, at
            # `add_final`; the server has no equivalent gate, so it happens here instead --
            # otherwise a blank line would merge two different speakers into one paragraph.
            continue
        if (
            merged
            and merged[-1].source == turn.source
            # Two readings of the screen are two moments, never one paragraph.
            and turn.source != SOURCE_SCREEN
        ):
            merged[-1] = Turn(turn.source, f"{merged[-1].text} {text}", turn.turn_no)
        else:
            merged.append(Turn(turn.source, text, turn.turn_no))
    for turn in merged:
        if turn.source == SOURCE_SCREEN:
            lines.extend(render_screen_turn(turn.text))
        else:
            lines.append(f"{label(turn.source)}: {turn.text}")

    for turn in partials:
        text = turn.text.strip()
        if not text:
            continue
        lines.append(f"{label(turn.source)} (still speaking): {text}")

    return "\n".join(lines)
