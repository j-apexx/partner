"""Text normalisation and the hallucination filter.

whisper-small reliably invents text over near-silence and breath noise -- "Thank you.",
"Okay.", subtitle credits. A live transcript where idle moments fill with phantom lines is
worse than one that occasionally misses a short word, so we filter aggressively.
"""

from __future__ import annotations

import difflib
import logging
import re
import unicodedata

from transcriber import TranscriptResult

logger = logging.getLogger(__name__)

_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_WS = re.compile(r"\s+")
#: Shortest token allowed to match approximately. Below it one differing character is a
#: different word ("the"/"they", "has"/"have"), and the misrecognitions worth tolerating are
#: longer words anyway.
_MIN_FUZZY_LEN = 4


def normalize_text(text: str) -> str:
    """Casefold, strip punctuation and collapse whitespace, for comparing two transcripts."""
    text = unicodedata.normalize("NFKC", text).casefold()
    text = _PUNCT.sub(" ", text)
    return _WS.sub(" ", text).strip()


def _close_enough(a: str, b: str, fuzz: float) -> bool:
    if len(a) < _MIN_FUZZY_LEN or len(b) < _MIN_FUZZY_LEN:
        return False
    m = difflib.SequenceMatcher(None, a, b)
    # quick_ratio and real_quick_ratio are cheap upper bounds on ratio.
    return m.real_quick_ratio() >= fuzz and m.quick_ratio() >= fuzz and m.ratio() >= fuzz


def _shared_tokens(ta: set[str], tb: set[str], fuzz: float) -> int:
    """How many of ``ta``'s tokens have a counterpart in ``tb``, each counterpart used once.

    With ``fuzz`` above zero a token also counts as shared when some unclaimed token in
    ``tb`` is at least that character-similar to it, which is what lets two transcripts of
    the same words agree despite misrecognitions.
    """
    exact = ta & tb
    if fuzz <= 0:
        return len(exact)
    shared = len(exact)
    unclaimed = tb - exact
    for token in ta - exact:
        match = next((other for other in unclaimed if _close_enough(token, other, fuzz)), None)
        if match is not None:
            unclaimed.discard(match)
            shared += 1
    return shared


def token_jaccard(a: str, b: str, fuzz: float = 0.0) -> float:
    """Similarity of two already-normalised strings, as token-set overlap."""
    ta, tb = set(a.split()), set(b.split())
    if not ta or not tb:
        return 0.0
    shared = _shared_tokens(ta, tb, fuzz)
    return shared / (len(ta) + len(tb) - shared)


def token_containment(needle: str, haystack: str, fuzz: float = 0.0) -> float:
    """Fraction of ``needle``'s tokens that appear in ``haystack``.

    Needed alongside Jaccard because the two channels segment differently: an echoed
    fragment like "ask not" sits inside a much longer ``They:`` line, which drags Jaccard
    down to ~0.25 even though every word is an echo.
    """
    tn, th = set(needle.split()), set(haystack.split())
    if not tn:
        return 0.0
    return _shared_tokens(tn, th, fuzz) / len(tn)


class HallucinationFilter:
    def __init__(
        self,
        *,
        max_no_speech_prob: float = 0.6,
        min_avg_logprob: float = -1.0,
        max_compression_ratio: float = 2.4,
        denylist: list[str] | None = None,
        suppress_immediate_repeat: bool = True,
    ) -> None:
        self._max_no_speech_prob = max_no_speech_prob
        self._min_avg_logprob = min_avg_logprob
        self._max_compression_ratio = max_compression_ratio
        self._denylist = {normalize_text(t) for t in (denylist or [])}
        self._suppress_repeat = suppress_immediate_repeat
        self._last: dict[int, str] = {}

    def clean(self, source: int, result: TranscriptResult) -> str:
        """Return the keepable text of ``result``, or ``""`` if it should be suppressed."""
        kept: list[str] = []
        for seg in result.segments:
            if not seg.text:
                continue
            if seg.no_speech_prob > self._max_no_speech_prob:
                logger.debug("drop (no_speech=%.2f): %s", seg.no_speech_prob, seg.text)
                continue
            if seg.avg_logprob < self._min_avg_logprob:
                logger.debug("drop (logprob=%.2f): %s", seg.avg_logprob, seg.text)
                continue
            if seg.compression_ratio > self._max_compression_ratio:
                logger.debug("drop (compression=%.2f): %s", seg.compression_ratio, seg.text)
                continue
            kept.append(seg.text)

        text = " ".join(kept).strip()
        if not text:
            return ""

        norm = normalize_text(text)
        if not norm:
            return ""
        if norm in self._denylist:
            logger.debug("drop (denylist): %s", text)
            return ""
        if self._suppress_repeat and self._last.get(source) == norm:
            logger.debug("drop (repeat of previous final): %s", text)
            return ""

        self._last[source] = norm
        return text

    def note_emitted(self, source: int, text: str) -> None:
        self._last[source] = normalize_text(text)
