"""Live captions: the low-latency half of transcription.

Two engines behind one seam:

* :class:`SherpaStreamingEngine` — a streaming Zipformer transducer (sherpa-onnx). The encoder
  is stateful per source and greedy transducer output is append-only, so tokens are emitted as
  audio arrives: measured ~0.3 s from spoken word to text, updating every 160 ms. This is what
  Teams and Meet do.
* :class:`WhisperCaptionEngine` — re-transcribes the utterance in progress with a small whisper
  model, about once a second. Needs no model download, but it is batch transcription with small
  batches: ~0.5 s latency and text arriving in ~1 s clumps. Kept as the fallback when the
  streaming model is not installed.

Why this is a separate protocol from :class:`transcriber.Transcriber`: a `Transcriber` is
request/response over a complete buffer, which is the right shape for finals. A streaming
recognizer is *stateful per source* — you push audio into it and poll — and forcing that
through a stateless call would mean rebuilding its state on every update, which is exactly the
cost we are trying to remove.
"""

from __future__ import annotations

import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from meeting_protocol import SAMPLE_RATE
from stabilizer import LocalAgreement
from transcriber import Transcriber

logger = logging.getLogger(__name__)

#: Fed before `input_finished` so the last word is not stuck in the model's lookahead window.
FLUSH_SILENCE_S = 0.3


@dataclass(slots=True)
class CaptionUpdate:
    """Caption text for the current segment.

    ``text`` is cumulative for the segment. ``committed`` is the part that will not change;
    ``tentative`` is the trailing word, which can still grow (the streaming model emits BPE
    pieces, so it passes through states like "fell" on the way to "fellow").
    """

    text: str
    committed: str
    tentative: str
    #: When the last emitted token was spoken, in seconds from the start of this segment.
    #: The model's own estimate; None when the engine cannot say. Used to timestamp the
    #: caption against the audio timeline rather than against arrival time.
    last_token_time: float | None = None


def split_trailing_word(text: str, last_token_time: float | None = None) -> CaptionUpdate:
    """Split so only the last word is provisional.

    With greedy transducer decoding nothing already emitted is ever revised, so the only thing
    still in motion is the word currently being spelled out.
    """
    stripped = text.rstrip()
    if not stripped:
        return CaptionUpdate("", "", "")
    cut = stripped.rfind(" ")
    if cut < 0:
        return CaptionUpdate(stripped, "", stripped, last_token_time)
    return CaptionUpdate(stripped, stripped[:cut], stripped[cut + 1 :], last_token_time)


class CaptionStream(Protocol):
    """One per audio source. Stateful; never share across sources or threads."""

    async def feed(self, audio: np.ndarray, *, speaking: bool) -> CaptionUpdate | None:
        """Push audio, return an update only when the text actually changed.

        ``speaking`` is the VAD's view of whether this frame is speech. The streaming engine
        ignores it and consumes everything; the whisper engine uses it to avoid running the
        model over silence, where it hallucinates.
        """
        ...

    def reset(self) -> None:
        """Start a new caption segment, at an utterance boundary."""
        ...

    async def flush(self) -> CaptionUpdate | None:
        """Drain whatever is still inside the model. The stream is unusable afterwards."""
        ...

    def close(self) -> None: ...


class CaptionEngine(Protocol):
    def create_stream(self) -> CaptionStream: ...
    async def load_async(self) -> None: ...
    def shutdown(self) -> None: ...
    @property
    def description(self) -> str: ...
    @property
    def loaded(self) -> bool: ...


# --------------------------------------------------------------------------- streaming


def _as_model_audio(audio: np.ndarray) -> np.ndarray:
    """Validate what we hand to sherpa-onnx.

    ``accept_waveform`` **silently accepts int16** and quietly degrades accuracy rather than
    raising, and a 2-D ``(1, N)`` array raises an opaque ``TypeError`` from pybind. Both are
    worth catching here with a real message.
    """
    if audio.dtype != np.float32:
        raise TypeError(
            f"caption audio must be float32 in [-1, 1], got {audio.dtype}; use "
            "transcriber.pcm_to_float32()"
        )
    if audio.ndim != 1:
        raise TypeError(f"caption audio must be 1-D, got shape {audio.shape}")
    return np.ascontiguousarray(audio)


class SherpaStreamingEngine:
    """A streaming transducer, shared by every source; one decode stream each."""

    def __init__(
        self,
        model_dir: str | Path,
        *,
        num_threads: int = 2,
        decoding_method: str = "greedy_search",
        workers: int = 2,
        provider: str = "cpu",
    ) -> None:
        self.model_dir = Path(model_dir)
        self._num_threads = num_threads
        self._decoding_method = decoding_method
        self._provider = provider
        self._recognizer = None
        self._pool = ThreadPoolExecutor(max_workers=max(1, workers), thread_name_prefix="caption")

    # --- files ---------------------------------------------------------------

    def _paths(self) -> dict[str, str]:
        """Resolve the model files, preferring int8 where both precisions ship."""

        def pick(*names: str) -> Path:
            for name in names:
                candidate = self.model_dir / name
                if candidate.exists():
                    return candidate
            raise FileNotFoundError(
                f"{self.model_dir}: none of {names} found. Download the caption model with "
                "`uv run python server/src/fetch_models.py`, or set MS_CAPTION_ENGINE=whisper."
            )

        return {
            "tokens": str(pick("tokens.txt")),
            "encoder": str(pick("encoder.int8.onnx", "encoder.onnx")),
            "decoder": str(pick("decoder.int8.onnx", "decoder.onnx")),
            "joiner": str(pick("joiner.int8.onnx", "joiner.onnx")),
        }

    @property
    def description(self) -> str:
        return f"{self.model_dir.name} (streaming/{self._provider})"

    @property
    def loaded(self) -> bool:
        return self._recognizer is not None

    def load(self) -> None:
        if self._recognizer is not None:
            return
        import sherpa_onnx

        paths = self._paths()  # raises a readable error before sherpa's bare AssertionError
        started = time.monotonic()
        self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            **paths,
            num_threads=self._num_threads,
            provider=self._provider,
            sample_rate=SAMPLE_RATE,
            feature_dim=80,
            # Greedy output is append-only. modified_beam_search can rewrite the whole
            # hypothesis, which would put the flicker back and need the stabilizer again.
            decoding_method=self._decoding_method,
            # We segment with webrtcvad and reset at our own utterance boundaries, so caption
            # segments line up exactly with the finals. sherpa's own endpointing is
            # decoder-driven and would be a second, disagreeing authority.
            enable_endpoint_detection=False,
        )
        logger.info(
            "loaded caption model %s in %.1fs", self.description, time.monotonic() - started
        )

    async def load_async(self) -> None:
        await asyncio.to_thread(self.load)

    def create_stream(self) -> SherpaCaptionStream:
        if self._recognizer is None:
            raise RuntimeError("caption model not loaded")
        return SherpaCaptionStream(self._recognizer, self._pool)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)
        self._recognizer = None


class SherpaCaptionStream:
    """One source's decode stream.

    Never touched by two threads at once. sherpa-onnx is safe decoding *different* streams in
    parallel, but one stream fed or finished while another thread is decoding it aborts the
    whole process (`features.cc: GetFrames ... >` or a segfault) -- and that is what the end of
    a session used to do: `Session.close` flushes each stream while the source's worker may
    still be mid-decode. So every operation that touches the stream holds `_lock`, a decode
    that outlives a cancelled caller keeps holding it until its thread is done, and a `reset`
    that arrives while the stream is busy waits for the next feed.
    """

    def __init__(self, recognizer, pool: ThreadPoolExecutor) -> None:
        self._recognizer = recognizer
        self._pool = pool
        self._stream = recognizer.create_stream()
        self._sent = ""
        self._lock = asyncio.Lock()
        self._reset_pending = False
        #: Set by `flush`: the stream has been told its input is finished and takes no more.
        self._finished = False

    async def feed(self, audio: np.ndarray, *, speaking: bool = True) -> CaptionUpdate | None:
        audio = _as_model_audio(audio)
        async with self._lock:
            stream = self._stream
            if stream is None or self._finished:
                return None
            if self._reset_pending:
                self._do_reset(stream)
            # Silence is fed too: the encoder is stateful and needs a continuous timeline.
            stream.accept_waveform(SAMPLE_RATE, audio)
            await self._drain(stream)
            return self._update(stream)

    async def _drain(self, stream) -> None:
        # Draining is mandatory, not an optimisation: undecoded frames accumulate in the
        # stream and the memory goes with them.
        while self._recognizer.is_ready(stream):
            await self._decode(stream)

    async def _decode(self, stream) -> None:
        # ~22ms of native compute with the GIL released, so it belongs off the loop.
        loop = asyncio.get_running_loop()
        future = loop.run_in_executor(self._pool, self._recognizer.decode_stream, stream)
        try:
            await asyncio.shield(future)
        except asyncio.CancelledError:
            # Cancelling us does not stop the thread. Keep the lock until it has finished, so
            # nothing else touches the stream while it is still being decoded.
            await asyncio.wait([future])
            raise

    def _update(self, stream) -> CaptionUpdate | None:
        result = self._recognizer.get_result_all(stream)
        text = result.text
        if text == self._sent:
            return None
        self._sent = text
        timestamps = result.timestamps or []
        return split_trailing_word(text, timestamps[-1] if timestamps else None)

    def reset(self) -> None:
        if self._stream is None:
            return
        if self._lock.locked():
            # Mid-decode: applied at the start of the next feed instead.
            self._reset_pending = True
            return
        self._do_reset(self._stream)

    def _do_reset(self, stream) -> None:
        self._recognizer.reset(stream)
        self._sent = ""
        self._reset_pending = False

    async def flush(self) -> CaptionUpdate | None:
        """Drain the lookahead window so nothing is left mid-decode.

        Returns nothing deliberately: at end of session the accurate final covers the tail,
        and a caption landing *after* its final would just leave stale text on screen.
        """
        async with self._lock:
            stream = self._stream
            if stream is None or self._finished:
                return None
            self._finished = True
            tail = np.zeros(int(FLUSH_SILENCE_S * SAMPLE_RATE), dtype=np.float32)
            stream.accept_waveform(SAMPLE_RATE, tail)
            stream.input_finished()
            await self._drain(stream)
            self._update(stream)
            return None

    def close(self) -> None:
        # Drops only this reference: an operation still running holds its own until it ends.
        self._stream = None


# --------------------------------------------------------------------------- whisper


class WhisperCaptionEngine:
    """Fallback: re-transcribe the utterance in progress with a small whisper model.

    Batch transcription with small batches. Kept because it needs no extra model download,
    but it cannot do better than ~0.5 s with text arriving in ~1 s clumps -- whisper pads
    every inference to a 30-second window, so each update costs the same regardless of how
    little new audio there is.
    """

    def __init__(
        self,
        transcriber: Transcriber,
        *,
        language: str | None = None,
        interval_ms: int = 400,
        min_speech_ms: int = 300,
        max_buffer_s: float = 30.0,
    ) -> None:
        self._transcriber = transcriber
        self._language = language
        self._interval = interval_ms / 1000
        self._min_samples = int(min_speech_ms * SAMPLE_RATE / 1000)
        self._max_samples = int(max_buffer_s * SAMPLE_RATE)

    @property
    def description(self) -> str:
        return f"{self._transcriber.description} (whisper captions)"

    @property
    def loaded(self) -> bool:
        return bool(getattr(self._transcriber, "loaded", True))

    async def load_async(self) -> None:
        loader = getattr(self._transcriber, "load_async", None)
        if loader is not None:
            await loader()

    def create_stream(self) -> WhisperCaptionStream:
        return WhisperCaptionStream(
            self._transcriber,
            language=self._language,
            interval=self._interval,
            min_samples=self._min_samples,
            max_samples=self._max_samples,
        )

    def shutdown(self) -> None:
        return None


class WhisperCaptionStream:
    def __init__(
        self,
        transcriber: Transcriber,
        *,
        language: str | None,
        interval: float,
        min_samples: int,
        max_samples: int,
    ) -> None:
        self._transcriber = transcriber
        self._language = language
        self._interval = interval
        self._min_samples = min_samples
        self._max_samples = max_samples
        self._chunks: list[np.ndarray] = []
        self._samples = 0
        self._last_run = 0.0
        self._busy = False
        self._stabilizer = LocalAgreement()
        self._sent = ""

    async def feed(self, audio: np.ndarray, *, speaking: bool = True) -> CaptionUpdate | None:
        # Only buffer speech: whisper invents text over silence.
        if speaking:
            self._chunks.append(audio)
            self._samples += audio.size
        if self._busy or self._samples < self._min_samples:
            return None
        now = time.monotonic()
        if now - self._last_run < self._interval:
            return None
        self._last_run = now
        return await self._transcribe()

    async def _transcribe(self) -> CaptionUpdate | None:
        buffer = np.concatenate(self._chunks)[-self._max_samples :]
        self._busy = True
        try:
            result = await self._transcriber.transcribe(buffer, language=self._language)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("whisper caption pass failed")
            return None
        finally:
            self._busy = False

        text = result.text.strip()
        if not text:
            return None
        # Each pass is an independent guess, so without this the caption rewrites itself.
        stable = self._stabilizer.update(text)
        if stable.text == self._sent:
            return None
        self._sent = stable.text
        return CaptionUpdate(
            stable.text,
            stable.committed,
            stable.tentative,
            last_token_time=self._samples / SAMPLE_RATE,
        )

    def reset(self) -> None:
        self._chunks.clear()
        self._samples = 0
        self._stabilizer.reset()
        self._sent = ""

    async def flush(self) -> CaptionUpdate | None:
        return None  # the whisper final covers the tail

    def close(self) -> None:
        self._chunks.clear()


def build_engine(settings, final_transcriber_factory=None) -> CaptionEngine | None:
    """Construct the engine named by ``MS_CAPTION_ENGINE``, or None when captions are off."""
    engine = settings.caption_engine
    if engine == "off":
        return None
    if engine == "streaming":
        return SherpaStreamingEngine(
            settings.caption_model_path(),
            num_threads=settings.caption_num_threads,
            decoding_method=settings.caption_decoding_method,
            workers=settings.caption_workers,
        )
    if engine == "whisper":
        if final_transcriber_factory is None:
            raise ValueError("the whisper caption engine needs a transcriber factory")
        return WhisperCaptionEngine(
            final_transcriber_factory(),
            language=settings.resolved_language(),
            interval_ms=settings.partial_interval_ms,
            min_speech_ms=settings.partial_min_speech_ms,
        )
    raise ValueError(f"unknown MS_CAPTION_ENGINE {engine!r}")
