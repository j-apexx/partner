"""Streaming utterance segmentation.

Pure and synchronous on purpose: no asyncio, no model, no I/O. All of the latency behaviour of
the product lives in here, and it is fully unit-testable with synthetic buffers.

The gate is webrtcvad (a few microseconds per frame) rather than Silero. faster-whisper does
bundle Silero, but ``get_speech_timestamps`` only accepts a whole array and the underlying
model re-zeros its recurrent state on every call, so there is no incremental streaming API to
use without reaching into private internals.
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass

from meeting_protocol import BYTES_PER_SAMPLE, SAMPLE_RATE, ms_to_samples

logger = logging.getLogger(__name__)

_WRAP = 1 << 32
_HALF_WRAP = 1 << 31


@dataclass(slots=True)
class Utterance:
    """A chunk of audio ready to transcribe."""

    source: int
    pcm: bytes
    start_sample: int
    end_sample: int
    #: Why we cut here: silence | soft | max | flush | gap | idle
    reason: str

    @property
    def start(self) -> float:
        return self.start_sample / SAMPLE_RATE

    @property
    def end(self) -> float:
        return self.end_sample / SAMPLE_RATE

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)


@dataclass(slots=True)
class SpeechInterval:
    start: float
    end: float


class VadSegmenter:
    """Feed it wire audio, get back utterances.

    Cut points, in priority order:

    * ``hangover_ms`` of trailing silence -> normal end of utterance.
    * more than ``soft_flush_ms`` of speech and a pause of ``soft_flush_pause_ms`` -> cut at a
      natural clause boundary, so a long turn still produces output promptly.
    * ``max_utterance_ms`` of audio -> hard cut mid-speech.
    """

    def __init__(
        self,
        source: int,
        *,
        vad_mode: int = 2,
        frame_ms: int = 20,
        hangover_ms: int = 600,
        preroll_ms: int = 300,
        min_utterance_ms: int = 250,
        soft_flush_ms: int = 4500,
        soft_flush_pause_ms: int = 200,
        max_utterance_ms: int = 7000,
        max_gap_ms: int = 2000,
        speech_history: int = 64,
    ) -> None:
        import webrtcvad

        if frame_ms not in (10, 20, 30):
            raise ValueError("webrtcvad only accepts 10, 20 or 30 ms frames")
        self.source = source
        self._vad = webrtcvad.Vad(vad_mode)
        self._frame_ms = frame_ms
        self._frame_samples = ms_to_samples(frame_ms)
        self._frame_bytes = self._frame_samples * BYTES_PER_SAMPLE
        self._hangover_ms = hangover_ms
        self._min_utterance_ms = min_utterance_ms
        self._soft_flush_ms = soft_flush_ms
        self._soft_flush_pause_ms = soft_flush_pause_ms
        self._max_utterance_ms = max_utterance_ms
        self._max_gap_samples = ms_to_samples(max_gap_ms)

        preroll_frames = max(1, round(preroll_ms / frame_ms))
        self._preroll: deque[bytes] = deque(maxlen=preroll_frames)

        self._buf = bytearray()
        self._buf_start = 0
        self._initialized = False
        self._wrap_offset = 0

        self._speech: list[bytes] = []
        self._in_speech = False
        self._start_sample = 0
        self._audio_ms = 0.0
        self._voiced_ms = 0.0
        self._silence_ms = 0.0
        self._last_voiced_end = 0

        #: Recent speech activity, used by echo suppression. Available as soon as an utterance
        #: is cut, i.e. well before its transcription comes back.
        self.speech_intervals: deque[SpeechInterval] = deque(maxlen=speech_history)

    # ------------------------------------------------------------------ public API

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    def feed(self, pcm: bytes | bytearray | memoryview, sample_index: int) -> list[Utterance]:
        """Absorb one wire frame. Returns any utterances it completed."""
        if len(pcm) % BYTES_PER_SAMPLE:
            raise ValueError("pcm must be a whole number of samples")

        out: list[Utterance] = []
        index = self._unwrap(sample_index)

        if not self._initialized:
            self._buf_start = index
            self._initialized = True
        else:
            expected = self._buf_start + len(self._buf) // BYTES_PER_SAMPLE
            if index > expected:
                gap = index - expected
                if gap <= self._max_gap_samples:
                    # Cover the hole with silence; the VAD then correctly ends the utterance.
                    self._buf.extend(b"\x00" * (gap * BYTES_PER_SAMPLE))
                else:
                    logger.debug(
                        "source %s: %.1fs gap, resetting segmenter", self.source, gap / SAMPLE_RATE
                    )
                    flushed = self.flush("gap")
                    if flushed is not None:
                        out.append(flushed)
                    self._buf.clear()
                    self._buf_start = index
            elif index < expected:
                stale = (expected - index) * BYTES_PER_SAMPLE
                if stale >= len(pcm):
                    return out  # duplicate frame, entirely already seen
                pcm = memoryview(pcm)[stale:]

        self._buf.extend(pcm)

        while len(self._buf) >= self._frame_bytes:
            frame = bytes(self._buf[: self._frame_bytes])
            del self._buf[: self._frame_bytes]
            frame_start = self._buf_start
            self._buf_start += self._frame_samples
            out.extend(self._consume_frame(frame, frame_start))

        return out

    def flush(self, reason: str = "flush") -> Utterance | None:
        """Close the in-progress utterance, if any (end of stream, idle source, big gap)."""
        if not self._in_speech:
            return None
        return self._cut(reason, continue_speech=False)

    def reset(self, hard: bool = True) -> None:
        """Drop all state. Used when a client reopens a capture device."""
        self._speech.clear()
        self._preroll.clear()
        self._in_speech = False
        self._audio_ms = self._voiced_ms = self._silence_ms = 0.0
        if hard:
            self._buf.clear()
            self._initialized = False
            self._wrap_offset = 0

    def pending(self) -> tuple[bytes, int, float] | None:
        """In-progress speech as ``(pcm, start_sample, voiced_ms)``, for partial transcripts."""
        if not self._in_speech or not self._speech:
            return None
        return b"".join(self._speech), self._start_sample, self._voiced_ms

    # ------------------------------------------------------------------ internals

    def _unwrap(self, sample_index: int) -> int:
        """Undo the uint32 wraparound of the on-wire sample index (~74.5h per source)."""
        index = sample_index + self._wrap_offset
        if self._initialized:
            expected = self._buf_start + len(self._buf) // BYTES_PER_SAMPLE
            if index < expected - _HALF_WRAP:
                self._wrap_offset += _WRAP
                index += _WRAP
        return index

    def _consume_frame(self, frame: bytes, frame_start: int) -> list[Utterance]:
        voiced = self._vad.is_speech(frame, SAMPLE_RATE)
        frame_end = frame_start + self._frame_samples

        if not self._in_speech:
            if not voiced:
                self._preroll.append(frame)
                return []
            # Speech onset: adopt the pre-roll so we do not clip the leading consonant.
            self._speech = list(self._preroll)
            self._start_sample = max(0, frame_start - len(self._speech) * self._frame_samples)
            self._preroll.clear()
            self._speech.append(frame)
            self._in_speech = True
            self._audio_ms = self._frame_ms * len(self._speech)
            self._voiced_ms = float(self._frame_ms)
            self._silence_ms = 0.0
            self._last_voiced_end = frame_end
            return []

        self._speech.append(frame)
        self._audio_ms += self._frame_ms
        if voiced:
            self._voiced_ms += self._frame_ms
            self._silence_ms = 0.0
            self._last_voiced_end = frame_end
        else:
            self._silence_ms += self._frame_ms

        if self._silence_ms >= self._hangover_ms:
            reason, keep_going = "silence", False
        elif (
            self._voiced_ms >= self._soft_flush_ms and self._silence_ms >= self._soft_flush_pause_ms
        ):
            reason, keep_going = "soft", False
        elif self._audio_ms >= self._max_utterance_ms:
            reason, keep_going = "max", voiced
        else:
            return []

        cut = self._cut(reason, continue_speech=keep_going, next_sample=frame_end)
        return [cut] if cut is not None else []

    def _cut(
        self, reason: str, *, continue_speech: bool, next_sample: int | None = None
    ) -> Utterance | None:
        pcm = b"".join(self._speech)
        start = self._start_sample
        end = max(self._last_voiced_end, start)
        voiced_ms = self._voiced_ms

        # Record activity even for utterances we are about to drop: a half-second of echoed
        # speech still needs to be known to the echo suppressor.
        if voiced_ms > 0:
            self.speech_intervals.append(
                SpeechInterval(start=start / SAMPLE_RATE, end=end / SAMPLE_RATE)
            )

        self._speech = []
        self._preroll.clear()
        self._audio_ms = self._voiced_ms = self._silence_ms = 0.0
        self._in_speech = False

        if continue_speech and next_sample is not None:
            # We cut mid-speech, so start the next utterance right away instead of waiting for
            # a fresh onset and losing the audio in between.
            self._in_speech = True
            self._start_sample = next_sample
            self._last_voiced_end = next_sample

        if voiced_ms < self._min_utterance_ms:
            # Too short to transcribe: whisper reliably hallucinates a "Thank you." here.
            logger.debug("source %s: dropping %.0fms utterance", self.source, voiced_ms)
            return None

        return Utterance(
            source=self.source, pcm=pcm, start_sample=start, end_sample=end, reason=reason
        )
