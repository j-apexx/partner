"""The interview so far, as text for a language model.

This used to be the only transcript there was. A server with a transcript store now keeps its
own, keyed by the ``session_id`` this client mints once per process, and says so in ``ready``
as ``transcript_owner`` -- so the buffer here has been *demoted* rather than replaced, and it
still has three jobs:

1. the model for what is on screen, which is what the renderer draws from;
2. the answer to "has anything been said yet?", checked on the ask hotkey before bothering the
   server -- still correct even when the server owns the transcript, because ``session_id`` is
   minted once per *process*, so this buffer is never emptier than the server's;
3. the fallback sent with an ``ask`` when the server has no transcript of its own: an older
   server, or one whose store is unreachable.

The third is why deleting it would be wrong even though the server usually wins. Dropping it
would break a *new* client against an *old* server, which is the mirror image of the
compatibility the optional ``Ask.transcript`` field exists to preserve.

The live partial matters more than it looks. VAD hangover is 600ms and whisper-small takes
several seconds, so a question's accurate final lands ~4s after the interviewer stops
talking. The candidate presses the key well inside that window, which means at ask time the
question usually exists *only* as a caption partial. Drop it and the answer addresses the
previous question.
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass

from render import label

#: Marks a transcript that had its oldest turns dropped, so the model knows it is looking at
#: the tail of a longer conversation rather than the start of a short one.
OMISSION_MARKER = "[earlier conversation omitted]"


@dataclass(slots=True)
class Turn:
    source: int
    text: str
    #: Monotonic arrival time. Only used to expire a stale partial.
    at: float


class TranscriptBuffer:
    """Finals in arrival order, plus the newest live partial per source.

    Arrival order, not timestamp order: the two sources have independent sample timelines and
    both restart at 0 when a capture device is reopened, so cross-source timestamps are not
    reliably comparable. Arrival order also matches what the candidate saw. The cost is that
    echo suppression can hold a mic final back by a few seconds, so ordering can invert
    locally -- acceptable, since the model needs only the coarse shape of the conversation.
    """

    def __init__(
        self,
        *,
        max_chars: int = 12000,
        max_turns: int = 200,
        partial_ttl_s: float = 8.0,
    ) -> None:
        self._max_chars = max_chars
        self._max_turns = max_turns
        self._partial_ttl_s = partial_ttl_s
        self._turns: deque[Turn] = deque()
        self._partials: dict[int, Turn] = {}
        self._chars = 0
        self._omitted = False

    def add_final(self, source: int, text: str) -> None:
        text = text.strip()
        if not text:
            return
        # The final supersedes the caption it was transcribed from, exactly as the renderer
        # drops that source's live caption; without this the same sentence appears twice.
        self._partials.pop(source, None)
        self._turns.append(Turn(source=source, text=text, at=time.monotonic()))
        self._chars += len(text)
        self._trim()

    def note_partial(self, source: int, text: str) -> None:
        text = text.strip()
        if not text:
            self._partials.pop(source, None)
            return
        self._partials[source] = Turn(source=source, text=text, at=time.monotonic())

    def _trim(self) -> None:
        while self._turns and (len(self._turns) > self._max_turns or self._chars > self._max_chars):
            self._chars -= len(self._turns.popleft().text)
            self._omitted = True

    def _live_partials(self, now: float) -> list[Turn]:
        return [turn for turn in self._partials.values() if now - turn.at <= self._partial_ttl_s]

    @property
    def empty(self) -> bool:
        return not self._turns and not self._live_partials(time.monotonic())

    def render(self, *, now: float | None = None) -> str:
        """Speaker-labelled text, consecutive turns by one speaker merged into a paragraph."""
        now = time.monotonic() if now is None else now
        lines: list[str] = [OMISSION_MARKER] if self._omitted else []

        merged: list[Turn] = []
        for turn in self._turns:
            if merged and merged[-1].source == turn.source:
                merged[-1] = Turn(turn.source, f"{merged[-1].text} {turn.text}", turn.at)
            else:
                merged.append(Turn(turn.source, turn.text, turn.at))
        lines.extend(f"{label(turn.source)}: {turn.text}" for turn in merged)

        # Last, and flagged: it is the most recent thing said and the least certain.
        for turn in sorted(self._live_partials(now), key=lambda t: t.at):
            lines.append(f"{label(turn.source)} (still speaking): {turn.text}")

        return "\n".join(lines)
