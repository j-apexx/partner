"""Echo suppression.

On laptop speakers the microphone hears the remote participants, so the same sentence is
transcribed twice and printed as both ``They:`` and ``You:``. Headphones are the only real fix
and the client says so, but we can catch most of it cheaply.

A mic utterance is suppressed only when **both** hold:

* it overlaps known speaker speech by more than ``overlap_ratio`` of its own duration, and
* its text is lexically close to a ``They:`` line in the same time window.

The comparison is deliberately fuzzy per token. Echoed speech reaches the mic through a
speaker and a room, so the two channels rarely produce the same words: "administered, or
upgraded the controls yourself" came back off the mic as "administrated, or upgraded
controllers themselves". On exact tokens that pair scores 0.42 Jaccard and survives; letting
near-identical words match each other puts it at 0.70.

Requiring both matters: dropping something the user actually said is far worse than printing a
duplicate, and the speaker channel is active during plenty of genuine cross-talk.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass

from filters import normalize_text, token_containment, token_jaccard
from segmenter import SpeechInterval

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class EmittedFinal:
    start: float
    end: float
    normalized: str


class EchoSuppressor:
    def __init__(
        self,
        *,
        overlap_ratio: float = 0.6,
        jaccard: float = 0.5,
        containment: float = 0.85,
        token_fuzz: float = 0.8,
        window_s: float = 3.0,
        history: int = 32,
    ) -> None:
        self._overlap_ratio = overlap_ratio
        self._jaccard = jaccard
        self._containment = containment
        self._token_fuzz = token_fuzz
        self._window_s = window_s
        self._speaker_finals: deque[EmittedFinal] = deque(maxlen=history)
        self.suppressed = 0

    def note_speaker_final(self, start: float, end: float, text: str) -> None:
        self._speaker_finals.append(
            EmittedFinal(start=start, end=end, normalized=normalize_text(text))
        )

    def overlaps_speaker_speech(
        self, start: float, end: float, intervals: deque[SpeechInterval]
    ) -> bool:
        duration = end - start
        if duration <= 0:
            return False
        overlap = 0.0
        for iv in intervals:
            overlap += max(0.0, min(end, iv.end) - max(start, iv.start))
        return overlap / duration >= self._overlap_ratio

    def is_echo(self, start: float, end: float, text: str) -> bool:
        """Does this mic final duplicate a nearby speaker final?"""
        norm = normalize_text(text)
        if not norm:
            return False
        tokens = norm.split()
        for final in self._speaker_finals:
            if final.end < start - self._window_s or final.start > end + self._window_s:
                continue
            fuzz = self._token_fuzz
            if token_jaccard(norm, final.normalized, fuzz) >= self._jaccard or (
                # A short echoed fragment is a subset of a longer "They:" line rather than
                # similar to it. Require at least two tokens: a single word is far too weak
                # a signal to drop something the user may genuinely have said.
                len(tokens) >= 2
                and token_containment(norm, final.normalized, fuzz) >= self._containment
            ):
                self.suppressed += 1
                logger.debug("suppressing echoed mic final: %s", text)
                return True
        return False
