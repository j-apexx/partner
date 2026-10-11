"""Turning a sequence of provisional transcripts into text that stops moving.

Re-transcribing a growing audio buffer gives a different answer every time, so raw partials
visibly rewrite themselves:

    "Like your cut"
    "What your country can do?"
    "What your country can do for you?"

LocalAgreement-2 fixes the display without waiting for the utterance to end: a word is
*committed* once two consecutive hypotheses agree on it, and committed words never change
again. Whatever follows is shown as a provisional tail. This is the same shape as the captions
in Teams and Meet -- stable text with a short, shifting edge.

Pure and synchronous; no model, no asyncio.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from filters import normalize_text


@dataclass(slots=True)
class Stabilized:
    #: Agreed by two consecutive hypotheses. Guaranteed never to change or shrink.
    committed: str
    #: The current best guess for what follows. Expect it to be rewritten.
    tentative: str

    @property
    def text(self) -> str:
        return f"{self.committed} {self.tentative}".strip()


def _words(text: str) -> list[str]:
    return text.split()


def _agreed_prefix(a: list[str], b: list[str]) -> int:
    """How many leading words two hypotheses agree on, ignoring case and punctuation.

    Comparing raw words would almost never agree: whisper happily returns "And so my" one
    moment and "And so, my" the next, and a comma should not stop a word from committing.
    """
    n = 0
    for x, y in zip(a, b, strict=False):
        if normalize_text(x) != normalize_text(y) or not normalize_text(x):
            break
        n += 1
    return n


@dataclass
class LocalAgreement:
    """Accumulates committed text across successive hypotheses for one utterance."""

    _previous: list[str] = field(default_factory=list)
    _committed: list[str] = field(default_factory=list)

    def update(self, text: str) -> Stabilized:
        words = _words(text)
        agreed = _agreed_prefix(words, self._previous)

        # Only ever extend. If a new hypothesis contradicts something already committed we
        # keep the committed form: a caption that rewrites settled text is worse than one
        # that is occasionally wrong about a word.
        if agreed > len(self._committed):
            self._committed = words[:agreed]

        tail = words[len(self._committed) :] if len(words) > len(self._committed) else []
        self._previous = words
        return Stabilized(committed=" ".join(self._committed), tentative=" ".join(tail))

    @property
    def committed(self) -> str:
        return " ".join(self._committed)

    def reset(self) -> None:
        self._previous = []
        self._committed = []
