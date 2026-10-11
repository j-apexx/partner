from __future__ import annotations

import asyncio
import itertools

import numpy as np
import pytest

from meeting_protocol import SAMPLE_RATE
from transcriber import TranscriptResult, TranscriptSegment


def speech(ms: float, f0: float = 140.0, amplitude: int = 12000, seed: int = 0) -> bytes:
    """Synthetic voiced audio that webrtcvad reliably classifies as speech.

    A pure tone is not usable here: webrtcvad adapts its noise model to a stationary sine and
    starts calling it silence after ~100 ms. This is a harmonic stack with an amplitude
    envelope and a noise floor, which looks enough like a vowel to stay voiced indefinitely.
    """
    n = int(SAMPLE_RATE * ms / 1000)
    t = np.arange(n) / SAMPLE_RATE
    rng = np.random.default_rng(seed)
    x = sum(np.sin(2 * np.pi * f0 * k * t + k) / k for k in range(1, 30))
    x = x / np.max(np.abs(x)) * (0.6 + 0.4 * np.sin(2 * np.pi * 5 * t))
    x = x * amplitude + rng.standard_normal(n) * 400
    return np.clip(x, -32768, 32767).astype(np.int16).tobytes()


def silence(ms: float) -> bytes:
    return b"\x00" * (int(SAMPLE_RATE * ms / 1000) * 2)


class FakeTranscriber:
    """Returns a unique, plausible transcript per call, without loading a model."""

    description = "fake"

    def __init__(self, texts: list[str] | None = None, delay: float = 0.0) -> None:
        self.texts = texts
        self.delay = delay
        self.calls: list[int] = []
        self.prompts: list[str | None] = []
        self._counter = itertools.count(1)

    async def load_async(self) -> None:
        return None

    def load(self) -> None:
        return None

    def shutdown(self) -> None:
        return None

    async def transcribe(self, audio, *, language=None, prompt=None) -> TranscriptResult:
        import asyncio

        if self.delay:
            await asyncio.sleep(self.delay)
        self.calls.append(int(audio.size))
        self.prompts.append(prompt)
        n = next(self._counter)
        text = self.texts[(n - 1) % len(self.texts)] if self.texts else f"utterance number {n}"
        return TranscriptResult(
            text=text,
            segments=[
                TranscriptSegment(
                    text=text,
                    start=0.0,
                    end=audio.size / SAMPLE_RATE,
                    no_speech_prob=0.01,
                    avg_logprob=-0.2,
                    compression_ratio=1.4,
                )
            ],
            language=language or "en",
        )


@pytest.fixture
def fake_transcriber() -> FakeTranscriber:
    return FakeTranscriber()


class FakeCaptionStream:
    """Replays a scripted sequence of hypotheses, one per fed frame of speech."""

    def __init__(self, texts: list[str]) -> None:
        self._texts = texts
        self._index = 0
        self.resets = 0
        self.flushed = False
        self.closed = False
        self.fed_dtypes: list[str] = []

    async def feed(self, audio, *, speaking: bool = True):
        from captions import split_trailing_word

        self.fed_dtypes.append(str(audio.dtype))
        if not speaking or self._index >= len(self._texts):
            return None
        text = self._texts[self._index]
        self._index += 1
        return split_trailing_word(text)

    def reset(self) -> None:
        self.resets += 1
        self._index = 0

    async def flush(self):
        self.flushed = True
        return None

    def close(self) -> None:
        self.closed = True


class FakeAnswerEngine:
    """Replays scripted answer pieces. Records what prompt and transcript it was handed."""

    description = "fake answers"

    def __init__(
        self, pieces=None, *, error=None, delay=0.0, stall=False, finish_reason=None
    ) -> None:
        # `is None`, not `or`: an explicit [] means "emit nothing", which is a case worth
        # being able to test and which `or` would silently replace with the default.
        if pieces is None:
            pieces = ["Sure. ", "I would start with ", "a hub-and-spoke VPC."]
        self.pieces = pieces
        self.error = error
        self.delay = delay
        self.stall = stall
        self.finish_reason = finish_reason
        self.calls: list[tuple[str, str]] = []

    def stream(self, *, system_prompt: str, transcript: str, outcome=None):
        # A plain def returning an async generator, matching the Protocol. Recording here
        # rather than inside the generator means a test can assert on the prompt without
        # having to consume the stream first.
        self.calls.append((system_prompt, transcript))

        async def gen():
            if self.error is not None:
                raise self.error
            for piece in self.pieces:
                if self.delay:
                    await asyncio.sleep(self.delay)
                yield piece
            if self.stall:
                await asyncio.sleep(3600)
            if outcome is not None and self.finish_reason:
                outcome["finish_reason"] = self.finish_reason

        return gen()

    async def shutdown(self) -> None:
        return None


class FakeCaptionEngine:
    """A caption engine that needs no model."""

    description = "fake captions"

    def __init__(self, texts: list[str] | None = None, loaded: bool = True) -> None:
        self._texts = texts or ["one", "one two", "one two three"]
        self.loaded = loaded
        self.streams: list[FakeCaptionStream] = []

    def create_stream(self) -> FakeCaptionStream:
        stream = FakeCaptionStream(list(self._texts))
        self.streams.append(stream)
        return stream

    async def load_async(self) -> None:
        self.loaded = True

    def shutdown(self) -> None:
        return None
