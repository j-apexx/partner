"""faster-whisper wrapper.

Two things in here are load-bearing and easy to get wrong:

1. ``WhisperModel.transcribe()`` returns a **lazy generator**. Only feature extraction happens
   when you call it; the encoder and decoder run as you iterate. If the iteration happens on
   the event loop thread it blocks the whole server for seconds, which among other things
   starves uvicorn's WebSocket ping handler and intermittently kills connections. So the
   generator is drained with ``list(...)`` *inside* the executor.

2. Concurrent ``transcribe()`` calls on one model instance are safe -- CTranslate2 is built for
   it and releases the GIL -- *provided* we never pass ``chunk_length``, because that makes the
   shared ``FeatureExtractor`` mutate its own state per call.
"""

from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)

INT16_SCALE = 32768.0
#: The mel front-end reflect-pads by 200 samples, so anything shorter is both a crash risk and
#: guaranteed nonsense.
MIN_SAMPLES = 400


@dataclass(slots=True)
class TranscriptSegment:
    text: str
    start: float
    end: float
    no_speech_prob: float = 0.0
    avg_logprob: float = 0.0
    compression_ratio: float = 0.0


@dataclass(slots=True)
class TranscriptResult:
    text: str
    segments: list[TranscriptSegment] = field(default_factory=list)
    language: str | None = None
    #: Wall-clock seconds the transcription took, for latency logging.
    elapsed: float = 0.0


def pcm_to_float32(pcm: bytes | bytearray | memoryview) -> np.ndarray:
    """Convert wire audio (int16 LE) to the float32 [-1, 1) range whisper expects.

    Passing raw int16 straight into faster-whisper silently produces log-mel garbage and
    fluent-sounding gibberish, so this conversion is mandatory.
    """
    samples = np.frombuffer(pcm, dtype="<i2")
    # frombuffer gives a read-only view; astype copies, which also makes it writable.
    return samples.astype(np.float32) / INT16_SCALE


class Transcriber(Protocol):
    """What the session layer needs. Implemented by the real model and by test fakes."""

    async def transcribe(
        self, audio: np.ndarray, *, language: str | None = None, prompt: str | None = None
    ) -> TranscriptResult: ...

    @property
    def description(self) -> str: ...


class FasterWhisperTranscriber:
    def __init__(
        self,
        *,
        model_size: str,
        device: str = "cpu",
        compute_type: str = "int8",
        cpu_threads: int = 0,
        num_workers: int = 2,
        download_root: str | None = None,
        local_files_only: bool = False,
        beam_size: int = 1,
        temperatures: list[float] | None = None,
        without_timestamps: bool = True,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.cpu_threads = cpu_threads
        self.num_workers = max(1, num_workers)
        self._download_root = download_root
        self._local_files_only = local_files_only
        self._beam_size = beam_size
        self._temperatures = list(temperatures or [0.0])
        self._without_timestamps = without_timestamps
        self._model = None
        # Sized to exactly num_workers: CTranslate2's job queue blocks until a slot frees up,
        # so a larger pool would just park threads and cost us the ability to drop stale work.
        self._pool = ThreadPoolExecutor(max_workers=self.num_workers, thread_name_prefix="whisper")

    @property
    def description(self) -> str:
        return f"{self.model_size} ({self.device}/{self.compute_type})"

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        """Blocking model load. Call from a thread; the first ever run downloads the weights."""
        if self._model is not None:
            return
        from faster_whisper import WhisperModel

        started = time.monotonic()
        logger.info("loading faster-whisper model %s", self.description)
        self._model = WhisperModel(
            self.model_size,
            device=self.device,
            compute_type=self.compute_type,
            cpu_threads=self.cpu_threads,
            num_workers=self.num_workers,
            download_root=self._download_root,
            local_files_only=self._local_files_only,
        )
        logger.info("model %s ready in %.1fs", self.description, time.monotonic() - started)

    async def load_async(self) -> None:
        await asyncio.to_thread(self.load)

    async def transcribe(
        self, audio: np.ndarray, *, language: str | None = None, prompt: str | None = None
    ) -> TranscriptResult:
        if self._model is None:
            raise RuntimeError("model not loaded")
        if audio.size < MIN_SAMPLES:
            return TranscriptResult(text="")
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._pool, self._transcribe_sync, audio, language, prompt
        )

    def _transcribe_sync(
        self, audio: np.ndarray, language: str | None, prompt: str | None
    ) -> TranscriptResult:
        assert self._model is not None
        started = time.monotonic()
        segments_iter, info = self._model.transcribe(
            audio,
            language=language,
            beam_size=self._beam_size,
            temperature=self._temperatures,
            without_timestamps=self._without_timestamps,
            # We hand whisper pre-trimmed utterances, so its own VAD would only add cost --
            # and it has an empty-audio crash path when it finds no speech at all.
            vad_filter=False,
            condition_on_previous_text=False,
            initial_prompt=prompt or None,
            word_timestamps=False,
        )
        # The generator is drained here, on the pool thread: this is where the model actually
        # runs. Never move this to the caller.
        segments = [
            TranscriptSegment(
                text=s.text.strip(),
                start=s.start,
                end=s.end,
                no_speech_prob=s.no_speech_prob,
                avg_logprob=s.avg_logprob,
                compression_ratio=s.compression_ratio,
            )
            for s in segments_iter
        ]
        return TranscriptResult(
            text=" ".join(s.text for s in segments if s.text).strip(),
            segments=segments,
            language=getattr(info, "language", language),
            elapsed=time.monotonic() - started,
        )

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
        self._model = None

    def retire(self) -> None:
        """Release the model once the transcriptions already running on it have finished.

        For a model being replaced while the server keeps running. Blocking: call from a thread.
        """
        self._pool.shutdown(wait=True)
        self._model = None
