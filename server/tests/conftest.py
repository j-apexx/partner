from __future__ import annotations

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
