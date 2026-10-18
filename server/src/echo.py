"""Echo suppression.

On laptop speakers the microphone hears the remote participants, so the same sentence is
transcribed twice and printed as both ``They:`` and ``You:``. Headphones are the only real fix
and the client says so, but we can catch most of it cheaply.

Two tests, either of which suppresses a mic utterance: the acoustic test below, and a text
test, which needs **both** of:

* the utterance overlaps known speaker speech by more than ``overlap_ratio`` of its duration, and
* its text is lexically close to a ``They:`` line in the same time window.

The comparison is deliberately fuzzy per token. Echoed speech reaches the mic through a
speaker and a room, so the two channels rarely produce the same words: "administered, or
upgraded the controls yourself" came back off the mic as "administrated, or upgraded
controllers themselves". On exact tokens that pair scores 0.42 Jaccard and survives; letting
near-identical words match each other puts it at 0.70.

Requiring both matters: dropping something the user actually said is far worse than printing a
duplicate, and the speaker channel is active during plenty of genuine cross-talk.

**The text check alone misses most real echo.** Whisper hears the echoed copy through speakers,
a room and the browser's own noise suppression, and writes different words for it: "I'm Robert
killing. I'm a senior network engineer" came back off the mic as "I'm Robert Kelly and I'm the
senior director", a Jaccard of 0.12. And when the server is behind, the speaker line it would
compare against may never be transcribed at all.

So there is a second, acoustic test that needs no text: :func:`envelope_correlation`. An echo's
loudness rises and falls with the meeting audio it is a copy of, syllable for syllable, a few
tens of milliseconds later; the user's own voice, even talking over the interviewer, does not.
A mic utterance whose 20 ms loudness envelope correlates with the speaker's, at a plausible
delay, is an echo, whatever the transcriber made of it. It runs on every mic utterance rather
than only those the speaker channel's segmenter has already marked as overlapping speech: that
segmenter cuts late (a long turn is still open when the mic line comes back), so gating on it
let most echo past untested. This works only when the two sources share a
timeline -- the desktop client stamps both from one audio clock -- and a client that does not
simply never passes it, leaving the text test as before.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass

import numpy as np

from filters import normalize_text, token_containment, token_jaccard
from meeting_protocol import SAMPLE_RATE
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


# ------------------------------------------------------------------ the acoustic test

#: The loudness envelope's resolution: 20 ms, the client's frame size, and fine enough to follow
#: syllables (~4-6 per second) with several points each.
ENVELOPE_FRAME = SAMPLE_RATE // 50
#: The envelope is compared over this dynamic range below its peak. Deeper than that is the
#: noise floor -- or the browser's noise suppression gating to digital zero -- and letting it in
#: would make every two silences look alike.
_ENVELOPE_RANGE_DB = 40.0
#: Below this much variation, a stretch of speaker audio is not speech worth comparing against.
_MIN_SPEAKER_SWING_DB = 15.0


class EnergyTrack:
    """Loudness per 20 ms frame of one source, on that source's sample timeline.

    A ring buffer, so it costs a few kilobytes however long the meeting runs. ``seconds`` must
    cover the longest utterance the segmenter emits plus the time it spends queued for
    transcription, or the speaker frames are overwritten before the mic line is checked.
    """

    def __init__(self, seconds: float = 120.0) -> None:
        self._size = int(seconds * SAMPLE_RATE / ENVELOPE_FRAME)
        self._frame = np.full(self._size, -1, dtype=np.int64)
        self._sumsq = np.zeros(self._size)
        self._count = np.zeros(self._size, dtype=np.int64)

    def reset(self) -> None:
        """Forget everything: the timeline restarted, so old frames describe other audio."""
        self._frame.fill(-1)

    def feed(self, pcm: bytes | bytearray | memoryview, sample_index: int) -> None:
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
        if not len(samples):
            return
        first = sample_index // ENVELOPE_FRAME
        last = (sample_index + len(samples) - 1) // ENVELOPE_FRAME
        for frame in range(first, last + 1):
            lo = max(frame * ENVELOPE_FRAME, sample_index) - sample_index
            hi = min((frame + 1) * ENVELOPE_FRAME, sample_index + len(samples)) - sample_index
            slot = frame % self._size
            if self._frame[slot] != frame:
                self._frame[slot] = frame
                self._sumsq[slot] = 0.0
                self._count[slot] = 0
            part = samples[lo:hi]
            self._sumsq[slot] += float(part @ part)
            self._count[slot] += hi - lo

    def levels(self, first_frame: int, count: int) -> np.ndarray:
        """dB per frame for ``count`` frames from ``first_frame``; NaN where nothing arrived."""
        frames = np.arange(first_frame, first_frame + count)
        slots = frames % self._size
        known = (self._frame[slots] == frames) & (self._count[slots] > 0)
        out = np.full(count, np.nan)
        out[known] = 10 * np.log10(self._sumsq[slots[known]] / self._count[slots[known]] + 1.0)
        return out


def _shape(levels: np.ndarray) -> np.ndarray:
    """Clip to the top of the range and smooth a little, keeping NaN where there was no audio."""
    known = np.isfinite(levels)
    if not known.any():
        return levels
    floor = np.nanmax(levels) - _ENVELOPE_RANGE_DB
    clipped = np.where(known, np.maximum(levels, floor), floor)
    # Three frames (60 ms): an acoustic delay is not a whole number of frames, and the smoothing
    # stops a half-frame offset from costing the correlation.
    smoothed = np.convolve(clipped, np.ones(3) / 3, mode="same")
    return np.where(known, smoothed, np.nan)


@dataclass(frozen=True, slots=True)
class EnvelopeMatch:
    #: Pearson correlation of the two loudness envelopes at the best lag.
    correlation: float
    #: How much later the mic heard it than the speaker channel carried it, in milliseconds.
    lag_ms: int


def envelope_correlation(
    mic: EnergyTrack,
    speaker: EnergyTrack,
    start_sample: int,
    end_sample: int,
    *,
    max_lag_ms: int = 300,
    lead_ms: int = 100,
    min_frames: int = 25,
) -> EnvelopeMatch | None:
    """How closely the mic's loudness over ``[start, end)`` follows the speaker's.

    Searched over delays from ``-lead_ms`` to ``+max_lag_ms`` -- an echo arrives late, by the
    output buffer, the room and the capture path, and only the two capture paths' different
    latencies can make it look early -- and the best delay wins. Only plausible delays are
    searched because every extra one is another chance for two unrelated voices to line up.
    ``None`` when there is too little audio on either side, or when the speaker channel was not
    carrying speech then.
    """
    first = start_sample // ENVELOPE_FRAME
    count = max(0, (end_sample - start_sample) // ENVELOPE_FRAME)
    if count < min_frames:
        return None
    late = max(0, max_lag_ms * SAMPLE_RATE // 1000 // ENVELOPE_FRAME)
    early = max(0, lead_ms * SAMPLE_RATE // 1000 // ENVELOPE_FRAME)
    m = _shape(mic.levels(first, count))
    # Speaker frames from `late` before the utterance to `early` after it.
    raw = speaker.levels(first - late, count + late + early)
    if np.isfinite(raw).sum() < min_frames:
        return None
    if np.nanmax(raw) - np.nanmin(raw) < _MIN_SPEAKER_SWING_DB:
        return None
    s_all = _shape(raw)

    best: EnvelopeMatch | None = None
    for shift in range(-early, late + 1):
        # A positive shift compares the mic against *earlier* speaker audio: echo arrives late.
        s = s_all[late - shift : late - shift + count]
        known = np.isfinite(m) & np.isfinite(s)
        if known.sum() < min_frames:
            continue
        a = m[known] - m[known].mean()
        b = s[known] - s[known].mean()
        denom = float(np.sqrt((a @ a) * (b @ b)))
        if denom <= 1e-9:
            continue
        r = float(a @ b) / denom
        if best is None or r > best.correlation:
            best = EnvelopeMatch(correlation=r, lag_ms=shift * ENVELOPE_FRAME * 1000 // SAMPLE_RATE)
    return best


# ------------------------------------------------------------------ the echo gate


class EchoGate:
    """Is this one mic frame only the meeting audio coming back through the speakers?

    The tests above judge a whole utterance after the fact, and by then the damage is done:
    the echo has held the mic's segmenter open, cost a transcription, and been on screen as a
    caption. This one runs per 20 ms frame, before the segmenter, so the meeting audio never
    opens a mic utterance at all.

    It is the classic double-talk test. Echo reaches the mic a fixed acoustic distance below
    the meeting audio that made it -- the speaker-to-mic coupling, a few tens of dB -- while
    your own voice comes from much closer. So the gate learns that distance as the session runs
    (``mic level - loudest speaker level a plausible delay earlier``, over frames where the
    meeting audio is playing) and calls a frame echo when it is no louder than echo usually
    is. Learned rather than fixed because it depends on the laptop, the volume and the
    browser's gain control, which moves it by tens of dB.

    The estimate is the median of what it has seen, plus ``margin_db``. Talking over the
    interviewer adds frames far *above* the echo level, and those cannot move a median until
    they are half of everything heard while the meeting audio plays -- in an interview, where
    you mostly listen while they talk, they never are. A lower percentile would be safer still
    against that, but it lands in echo's quiet tail (the loudest speaker frame nearby is often
    well above the one being echoed), and the threshold then sits under the echo it is meant
    to catch: in simulation, the 20th percentile let three times as much through as the median.
    Frames with no meeting audio playing are never vetoed, so
    whatever you say into a quiet call is kept, whatever the estimate. Until it has seen
    enough of the meeting audio it vetoes nothing.

    With headphones there is no echo, and then the only frames it sees during the meeting
    audio are your own, so the "echo level" it learns is your voice. Hence ``armed``: the
    session vetoes only once the acoustic test has actually heard echo in this meeting, and
    until then the gate only learns.
    """

    def __init__(
        self,
        speaker: EnergyTrack,
        *,
        margin_db: float = 6.0,
        speaker_snr_db: float = 15.0,
        speaker_min_db: float = 30.0,
        max_lag_ms: int = 300,
        lead_ms: int = 100,
        percentile: float = 50.0,
        history: int = 1500,
        warmup: int = 100,
    ) -> None:
        self._speaker = speaker
        self._margin_db = margin_db
        self._speaker_snr_db = speaker_snr_db
        self._speaker_min_db = speaker_min_db
        self._late = max(0, max_lag_ms * SAMPLE_RATE // 1000 // ENVELOPE_FRAME)
        self._early = max(0, lead_ms * SAMPLE_RATE // 1000 // ENVELOPE_FRAME)
        self._percentile = percentile
        self._warmup = warmup
        self._seen: deque[float] = deque(maxlen=history)
        self._since_update = 0
        self._threshold: float | None = None
        self.vetoed = 0

    @property
    def threshold_db(self) -> float | None:
        """How far below the meeting audio a mic frame may be and still count as echo."""
        return self._threshold

    def reset(self) -> None:
        self._seen.clear()
        self._since_update = 0
        self._threshold = None

    def _playing_db(self, speaker_floor_db: float | None) -> float:
        """The speaker level above which the meeting audio counts as playing."""
        floor = speaker_floor_db if speaker_floor_db is not None else 0.0
        return max(floor + self._speaker_snr_db, self._speaker_min_db)

    def playing_fraction(
        self, start_sample: int, end_sample: int, speaker_floor_db: float | None
    ) -> float | None:
        """Share of ``[start, end)`` of mic audio during which the meeting audio was playing,
        at any delay an echo could have; ``None`` when there is no meeting audio to judge by."""
        first = start_sample // ENVELOPE_FRAME
        count = (end_sample - start_sample) // ENVELOPE_FRAME
        if count <= 0:
            return None
        width = self._late + self._early + 1
        raw = self._speaker.levels(first - self._late, count + width - 1)
        if not np.isfinite(raw).any():
            return None
        raw = np.where(np.isfinite(raw), raw, -np.inf)
        # Window i covers the same speaker frames `is_echo` looks at for mic frame first + i.
        loudest = np.lib.stride_tricks.sliding_window_view(raw, width).max(axis=1)
        return float((loudest >= self._playing_db(speaker_floor_db)).mean())

    def is_echo(
        self,
        frame_start: int,
        level_db: float,
        speaker_floor_db: float | None,
        *,
        armed: bool = True,
    ) -> bool:
        first = frame_start // ENVELOPE_FRAME - self._late
        around = self._speaker.levels(first, self._late + self._early + 1)
        if not np.isfinite(around).any():
            return False
        loudest = float(np.nanmax(around))
        if loudest < self._playing_db(speaker_floor_db):
            return False  # nothing playing: whatever the mic hears is not the meeting
        distance = level_db - loudest
        self._seen.append(distance)
        self._since_update += 1
        # Refreshed every 25 frames (half a second): a percentile of 1500 values is cheap, but
        # not free at 50 frames a second, and the estimate moves slowly anyway.
        if len(self._seen) >= self._warmup and (
            self._threshold is None or self._since_update >= 25
        ):
            self._since_update = 0
            self._threshold = float(np.percentile(self._seen, self._percentile)) + self._margin_db
        if not armed or self._threshold is None or distance >= self._threshold:
            return False
        self.vetoed += 1
        return True
