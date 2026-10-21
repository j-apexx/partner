"""Caption engine tests. The sherpa recognizer is faked, so these need no model."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from conftest import FakeTranscriber

from captions import (
    SherpaCaptionStream,
    WhisperCaptionEngine,
    _as_model_audio,
    split_trailing_word,
)
from meeting_protocol import SAMPLE_RATE

# ---------------------------------------------------------------- word splitting


@pytest.mark.parametrize(
    ("text", "committed", "tentative"),
    [
        ("", "", ""),
        ("   ", "", ""),
        ("what", "", "what"),
        ("what your", "what", "your"),
        ("what your coun", "what your", "coun"),
        ("what your country can do", "what your country can", "do"),
        ("trailing space ", "trailing", "space"),
    ],
)
def test_split_trailing_word(text, committed, tentative):
    out = split_trailing_word(text)
    assert out.committed == committed
    assert out.tentative == tentative
    assert out.text.startswith(out.committed)


def test_only_the_last_word_is_ever_provisional():
    """Streaming output is append-only, so only the word being spelled out can change."""
    previous = ""
    for text in ["fe", "fell", "fellow", "fellow amer", "fellow americans"]:
        out = split_trailing_word(text)
        assert out.committed.startswith(previous) or previous.startswith(out.committed)
        previous = out.committed


# ---------------------------------------------------------------- audio validation


def test_int16_audio_is_rejected_loudly():
    """sherpa-onnx accepts int16 silently and degrades accuracy, so we must catch it."""
    with pytest.raises(TypeError, match="float32"):
        _as_model_audio(np.zeros(160, dtype=np.int16))


def test_two_dimensional_audio_is_rejected():
    with pytest.raises(TypeError, match="1-D"):
        _as_model_audio(np.zeros((1, 160), dtype=np.float32))


def test_float32_audio_passes_through_contiguous():
    out = _as_model_audio(np.zeros(320, dtype=np.float32)[::2])
    assert out.flags["C_CONTIGUOUS"]
    assert out.dtype == np.float32


# ---------------------------------------------------------------- streaming stream


class _FakeStream:
    def __init__(self) -> None:
        self.fed: list[int] = []
        self.finished = False


class _FakeRecognizer:
    """Mimics OnlineRecognizer: ready after each feed, text grows word by word."""

    def __init__(self, words: list[str]) -> None:
        self._words = words
        self._emitted: dict[int, int] = {}
        self._pending: dict[int, int] = {}
        self.decodes = 0
        self.resets = 0

    def create_stream(self):
        stream = _FakeStream()
        self._emitted[id(stream)] = 0
        self._pending[id(stream)] = 0
        return stream

    def is_ready(self, stream) -> bool:
        return self._pending[id(stream)] > 0

    def decode_stream(self, stream) -> None:
        self.decodes += 1
        self._pending[id(stream)] -= 1
        self._emitted[id(stream)] = min(self._emitted[id(stream)] + 1, len(self._words))

    def get_result(self, stream) -> str:
        return " ".join(self._words[: self._emitted[id(stream)]])

    def get_result_all(self, stream):
        n = self._emitted[id(stream)]
        # The real result carries per-token timestamps in seconds from the segment start.
        return SimpleNamespace(
            text=" ".join(self._words[:n]),
            timestamps=[round(0.16 * (i + 1), 2) for i in range(n)],
            tokens=list(self._words[:n]),
        )

    def reset(self, stream) -> None:
        self.resets += 1
        self._emitted[id(stream)] = 0

    # test helper: the real one queues work inside accept_waveform
    def arm(self, stream, n: int = 1) -> None:
        self._pending[id(stream)] += n


def _armed_stream(words: list[str]):
    recognizer = _FakeRecognizer(words)
    stream = SherpaCaptionStream(recognizer, pool=None)

    original = stream._stream.__class__
    assert original is _FakeStream

    def accept(sample_rate, audio):
        recognizer.arm(stream._stream)

    stream._stream.accept_waveform = accept
    stream._stream.input_finished = lambda: None
    return recognizer, stream


async def test_feed_emits_only_when_the_text_changes():
    recognizer, stream = _armed_stream(["one", "two"])
    frame = np.zeros(320, dtype=np.float32)

    assert (await stream.feed(frame)).text == "one"
    assert (await stream.feed(frame)).text == "one two"
    # Nothing new decoded: no update rather than a duplicate message.
    recognizer._pending[id(stream._stream)] = 1
    assert await stream.feed(frame) is None


async def test_feed_drains_the_decoder_completely():
    """Leaving frames undecoded leaks memory, so the drain is mandatory."""
    recognizer, stream = _armed_stream(["a", "b", "c", "d"])

    def accept(sample_rate, audio):
        recognizer.arm(stream._stream, 3)

    stream._stream.accept_waveform = accept
    await stream.feed(np.zeros(320, dtype=np.float32))
    assert recognizer.decodes == 3
    assert not recognizer.is_ready(stream._stream)


async def test_feed_rejects_int16():
    _, stream = _armed_stream(["one"])
    with pytest.raises(TypeError):
        await stream.feed(np.zeros(320, dtype=np.int16))


async def test_reset_starts_a_new_segment():
    recognizer, stream = _armed_stream(["one", "two"])
    frame = np.zeros(320, dtype=np.float32)
    await stream.feed(frame)
    stream.reset()
    assert recognizer.resets == 1
    # Text restarts, and the same first word is sent again for the new segment.
    assert (await stream.feed(frame)).text == "one"


async def test_flush_feeds_trailing_silence_so_the_last_word_arrives():
    recognizer, stream = _armed_stream(["one", "two"])
    fed: list[int] = []
    stream._stream.accept_waveform = lambda sr, audio: (
        fed.append(audio.size),
        recognizer.arm(stream._stream),
    )
    finished: list[bool] = []
    stream._stream.input_finished = lambda: finished.append(True)

    await stream.flush()
    assert fed and fed[0] == int(0.3 * SAMPLE_RATE)
    assert finished == [True]


# ---------------------------------------------------------------- whisper fallback


async def test_whisper_engine_ignores_silence():
    """whisper invents text over silence, so the fallback must only buffer speech."""
    transcriber = FakeTranscriber()
    engine = WhisperCaptionEngine(transcriber, interval_ms=0, min_speech_ms=100)
    stream = engine.create_stream()
    frame = np.zeros(1600, dtype=np.float32)  # 100ms

    for _ in range(5):
        assert await stream.feed(frame, speaking=False) is None
    assert transcriber.calls == []

    assert await stream.feed(frame, speaking=True) is not None
    assert transcriber.calls


async def test_whisper_engine_waits_for_enough_speech():
    transcriber = FakeTranscriber()
    engine = WhisperCaptionEngine(transcriber, interval_ms=0, min_speech_ms=500)
    stream = engine.create_stream()
    assert await stream.feed(np.zeros(1600, dtype=np.float32), speaking=True) is None
    assert transcriber.calls == []


async def test_whisper_engine_stabilizes_its_output():
    """Each whisper pass is an independent guess, so settled text must not be rewritten."""
    transcriber = FakeTranscriber(texts=["what your coun", "what your country", "what your cat"])
    engine = WhisperCaptionEngine(transcriber, interval_ms=0, min_speech_ms=10)
    stream = engine.create_stream()
    frame = np.zeros(1600, dtype=np.float32)

    committed = []
    for _ in range(3):
        update = await stream.feed(frame, speaking=True)
        if update is not None:
            committed.append(update.committed)
    for earlier, later in zip(committed, committed[1:], strict=False):
        assert later.startswith(earlier)


async def test_whisper_engine_reset_clears_the_buffer():
    transcriber = FakeTranscriber()
    engine = WhisperCaptionEngine(transcriber, interval_ms=0, min_speech_ms=100)
    stream = engine.create_stream()
    await stream.feed(np.zeros(3200, dtype=np.float32), speaking=True)
    before = len(transcriber.calls)
    stream.reset()
    assert await stream.feed(np.zeros(160, dtype=np.float32), speaking=True) is None
    assert len(transcriber.calls) == before


# ---------------------------------------------------------------- one stream, one thread at a time


class _SlowRecognizer(_FakeRecognizer):
    """A decode that blocks in its thread until released, and notices any overlap on one stream
    -- which the real recognizer answers by aborting the whole server process."""

    def __init__(self, words: list[str]) -> None:
        super().__init__(words)
        import threading

        self.release = threading.Event()
        self.started = threading.Event()
        self.busy: set[int] = set()
        self.overlaps = 0

    def touch(self, stream) -> None:
        if id(stream) in self.busy:
            self.overlaps += 1

    def decode_stream(self, stream) -> None:
        self.touch(stream)
        self.busy.add(id(stream))
        self.started.set()
        self.release.wait(5)
        self.busy.discard(id(stream))
        super().decode_stream(stream)

    def reset(self, stream) -> None:
        self.touch(stream)
        super().reset(stream)


def _slow_stream(words: list[str]):
    from concurrent.futures import ThreadPoolExecutor

    recognizer = _SlowRecognizer(words)
    stream = SherpaCaptionStream(recognizer, pool=ThreadPoolExecutor(max_workers=2))

    def accept(sample_rate, audio):
        recognizer.touch(stream._stream)
        recognizer.arm(stream._stream)

    def finished():
        recognizer.touch(stream._stream)

    stream._stream.accept_waveform = accept
    stream._stream.input_finished = finished
    return recognizer, stream


async def _until(event) -> None:
    import asyncio

    while not event.is_set():
        await asyncio.sleep(0.005)


async def test_a_flush_waits_for_a_decode_already_running():
    """Session.close flushes while the source's worker may be mid-decode."""
    import asyncio

    recognizer, stream = _slow_stream(["one", "two"])
    feeding = asyncio.create_task(stream.feed(np.zeros(320, dtype=np.float32)))
    await _until(recognizer.started)
    flushing = asyncio.create_task(stream.flush())
    await asyncio.sleep(0.05)
    recognizer.release.set()
    await asyncio.gather(feeding, flushing)
    assert recognizer.overlaps == 0


async def test_a_cancelled_feed_holds_the_stream_until_its_decode_ends():
    """Cancelling the worker does not stop the decode thread, so the flush that follows waits."""
    import asyncio

    recognizer, stream = _slow_stream(["one", "two"])
    feeding = asyncio.create_task(stream.feed(np.zeros(320, dtype=np.float32)))
    await _until(recognizer.started)
    feeding.cancel()
    flushing = asyncio.create_task(stream.flush())
    await asyncio.sleep(0.05)
    assert not feeding.done()  # still waiting for its thread
    recognizer.release.set()
    with pytest.raises(asyncio.CancelledError):
        await feeding
    await flushing
    assert recognizer.overlaps == 0


async def test_a_reset_mid_decode_waits_for_the_next_feed():
    import asyncio

    recognizer, stream = _slow_stream(["one", "two"])
    feeding = asyncio.create_task(stream.feed(np.zeros(320, dtype=np.float32)))
    await _until(recognizer.started)
    stream.reset()
    assert recognizer.resets == 0
    recognizer.release.set()
    await feeding
    await stream.feed(np.zeros(320, dtype=np.float32))
    assert recognizer.resets == 1
    assert recognizer.overlaps == 0


async def test_nothing_is_fed_after_the_flush():
    recognizer, stream = _slow_stream(["one"])
    recognizer.release.set()
    await stream.flush()
    assert await stream.feed(np.zeros(320, dtype=np.float32)) is None
    stream.close()
    assert await stream.flush() is None
