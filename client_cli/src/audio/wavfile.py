"""WAV replay source.

This is what makes the whole pipeline testable without audio hardware: point one of these at
a WAV file per source and the client behaves exactly as it does on a real Windows machine,
including real-time pacing. It is also how the 48 kHz stereo resample path gets exercised on
a Linux dev box.
"""

from __future__ import annotations

import time
import wave
from pathlib import Path

import numpy as np

from audio.base import AudioSourceError
from audio.resample import FrameConverter
from meeting_protocol import SAMPLE_RATE, frame_bytes


class WavFileSource:
    def __init__(
        self,
        source: int,
        path: str | Path,
        *,
        frame_ms: int = 40,
        loop: bool = False,
        delay: float = 0.0,
        gain: float = 1.0,
        realtime: bool = True,
    ) -> None:
        self.source = source
        self.path = Path(path)
        self.name = f"wav:{self.path.name}"
        self._frame_ms = frame_ms
        self._loop = loop
        self._delay = delay
        self._gain = gain
        self._realtime = realtime
        self._wav: wave.Wave_read | None = None
        self._converter: FrameConverter | None = None
        self._native_frames = 0
        self._started = 0.0
        self._emitted_samples = 0
        self._exhausted = False

    def open(self) -> None:
        try:
            wav = wave.open(str(self.path), "rb")
        except (OSError, wave.Error) as exc:
            raise AudioSourceError(f"cannot read {self.path}: {exc}") from exc
        if wav.getsampwidth() != 2:
            wav.close()
            raise AudioSourceError(f"{self.path}: only 16-bit PCM WAV is supported")
        self._wav = wav
        rate, channels = wav.getframerate(), wav.getnchannels()
        self._converter = FrameConverter(rate, channels)
        # Read in native-rate chunks that correspond to one wire frame.
        self._native_frames = max(1, round(self._frame_ms * rate / 1000))
        self.name = f"wav:{self.path.name} ({rate} Hz, {channels}ch)"
        self._started = time.monotonic() + self._delay
        self._emitted_samples = 0
        self._exhausted = False

    def read(self) -> bytes:
        if self._wav is None or self._converter is None:
            raise AudioSourceError("source is not open")

        if self._realtime:
            # Pace against a fixed origin so drift cannot accumulate.
            target = self._started + self._emitted_samples / SAMPLE_RATE
            sleep_for = target - time.monotonic()
            if sleep_for > 0:
                time.sleep(sleep_for)

        if self._exhausted:
            # Keep emitting silence so the server sees a live but quiet source rather than a
            # stalled one, and so an unfinished utterance gets its hangover.
            pcm = b"\x00" * frame_bytes(self._frame_ms)
            self._emitted_samples += len(pcm) // 2
            return pcm

        raw = self._wav.readframes(self._native_frames)
        if not raw:
            if self._loop:
                self._wav.rewind()
                raw = self._wav.readframes(self._native_frames)
            else:
                self._exhausted = True
                tail = self._converter.flush()
                self._emitted_samples += len(tail) // 2
                return tail

        if self._gain != 1.0:
            samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) * self._gain
            raw = np.clip(samples, -32768, 32767).astype(np.int16).tobytes()

        pcm = self._converter.convert(raw)
        self._emitted_samples += len(pcm) // 2
        return pcm

    @property
    def exhausted(self) -> bool:
        return self._exhausted

    def close(self) -> None:
        if self._wav is not None:
            self._wav.close()
            self._wav = None
