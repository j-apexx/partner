"""Transcriber tests, with a stub standing in for CTranslate2."""

from __future__ import annotations

import threading
import types

import numpy as np
import pytest

from transcriber import FasterWhisperTranscriber, pcm_to_float32


def test_pcm_to_float32_scales_into_whisper_range():
    pcm = np.array([0, 32767, -32768, 16384], dtype="<i2").tobytes()
    out = pcm_to_float32(pcm)
    assert out.dtype == np.float32
    assert out[0] == 0.0
    assert out[1] == pytest.approx(0.99997, abs=1e-4)
    assert out[2] == pytest.approx(-1.0)
    assert out[3] == pytest.approx(0.5)


def test_pcm_to_float32_result_is_writable():
    # np.frombuffer hands back a read-only view; whisper's feature extractor needs to own it.
    out = pcm_to_float32(b"\x00\x00\x01\x00")
    out[0] = 1.0


class _StubModel:
    """Yields segments lazily, exactly as WhisperModel.transcribe does."""

    def __init__(self) -> None:
        self.generator_threads: list[str] = []

    def transcribe(self, audio, **kwargs):
        self.kwargs = kwargs

        def gen():
            self.generator_threads.append(threading.current_thread().name)
            yield types.SimpleNamespace(
                text=" hello there",
                start=0.0,
                end=1.0,
                no_speech_prob=0.01,
                avg_logprob=-0.2,
                compression_ratio=1.2,
            )

        return gen(), types.SimpleNamespace(language="en")


async def test_generator_is_drained_off_the_event_loop():
    """The single most important invariant in the server.

    ``WhisperModel.transcribe`` returns a lazy generator: the encoder and decoder run while
    it is iterated. If that iteration ever moves back onto the event loop thread, the whole
    server stalls for seconds per utterance and WebSocket pings start timing out.
    """
    transcriber = FasterWhisperTranscriber(model_size="tiny", num_workers=1)
    stub = _StubModel()
    transcriber._model = stub

    result = await transcriber.transcribe(np.zeros(16000, dtype=np.float32), language="en")

    assert result.text == "hello there"
    assert len(stub.generator_threads) == 1
    assert stub.generator_threads[0].startswith("whisper")
    assert stub.generator_threads[0] != threading.current_thread().name
    transcriber.shutdown()


async def test_transcribe_options_avoid_the_known_traps():
    transcriber = FasterWhisperTranscriber(
        model_size="tiny", num_workers=1, beam_size=1, temperatures=[0.0]
    )
    stub = _StubModel()
    transcriber._model = stub
    await transcriber.transcribe(np.zeros(16000, dtype=np.float32), language="en")

    kwargs = stub.kwargs
    # chunk_length would make the shared FeatureExtractor mutate itself per call, which is
    # what makes concurrent transcription on one model unsafe.
    assert "chunk_length" not in kwargs
    assert kwargs["temperature"] == [0.0]
    assert kwargs["beam_size"] == 1
    assert kwargs["without_timestamps"] is True
    assert kwargs["vad_filter"] is False
    assert kwargs["condition_on_previous_text"] is False
    assert kwargs["word_timestamps"] is False
    assert kwargs["language"] == "en"
    transcriber.shutdown()


async def test_very_short_audio_is_not_sent_to_the_model():
    transcriber = FasterWhisperTranscriber(model_size="tiny", num_workers=1)
    stub = _StubModel()
    transcriber._model = stub
    result = await transcriber.transcribe(np.zeros(100, dtype=np.float32))
    assert result.text == ""
    assert not stub.generator_threads
    transcriber.shutdown()


async def test_pool_size_matches_num_workers():
    # CTranslate2's job queue blocks when all inter_threads slots are busy, so a larger pool
    # would just park threads.
    transcriber = FasterWhisperTranscriber(model_size="tiny", num_workers=3)
    assert transcriber._pool._max_workers == 3
    transcriber.shutdown()
