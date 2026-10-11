"""Audio capture backends."""

from __future__ import annotations

import logging
import sys

from audio.base import AudioSource, AudioSourceError, DeviceChanged, DeviceUnavailable

logger = logging.getLogger(__name__)

#: Tried in this order by ``--backend auto``.
WINDOWS_BACKENDS = ("soundcard", "portaudio")

__all__ = [
    "AudioSource",
    "AudioSourceError",
    "DeviceChanged",
    "DeviceUnavailable",
    "FallbackSource",
    "WINDOWS_BACKENDS",
    "default_backend",
    "has_hardware_capture",
    "list_devices",
    "make_source",
]


def default_backend() -> str:
    """The concrete backend ``--backend auto`` prefers on this platform."""
    return "soundcard" if sys.platform == "win32" else "wav"


def has_hardware_capture() -> bool:
    return sys.platform == "win32"


class FallbackSource:
    """Opens the first backend that works, then delegates to it.

    Windows audio drivers vary enough that neither backend covers every machine: soundcard
    asserts unless the device's mix format is extensible float32, which plenty of USB headsets
    are not, while PortAudio cannot always find a loopback counterpart. Trying both in turn
    beats making the user diagnose it and pass a flag.
    """

    def __init__(self, candidates: list[AudioSource]) -> None:
        if not candidates:
            raise AudioSourceError("no capture backends available")
        self._candidates = candidates
        self._active: AudioSource | None = None
        self.source = candidates[0].source
        self.name = "unopened"

    def open(self) -> None:
        if self._active is not None:
            self.close()
        failures: list[str] = []
        for candidate in self._candidates:
            backend = type(candidate).__name__.removesuffix("Source").lower()
            try:
                candidate.open()
            except AudioSourceError as exc:
                logger.info("%s backend unusable: %s", backend, exc)
                failures.append(f"{backend}: {exc}")
                continue
            self._active = candidate
            self.name = candidate.name
            if failures:
                # Say so: silently using the second-choice backend hides a real difference
                # in behaviour (its own resampling, its own idle handling).
                logger.warning("using the %s backend (%s)", backend, "; ".join(failures))
            return
        raise DeviceUnavailable(" / ".join(failures))

    def read(self) -> bytes:
        if self._active is None:
            raise AudioSourceError("source is not open")
        return self._active.read()

    def close(self) -> None:
        active, self._active = self._active, None
        if active is not None:
            active.close()


def _build(backend: str, source: int, *, device: str | None, frame_ms: int) -> AudioSource:
    if backend == "soundcard":
        from audio.wasapi import SoundcardSource

        return SoundcardSource(source, device=device, frame_ms=frame_ms)
    if backend == "portaudio":
        from audio.portaudio import PortAudioSource

        return PortAudioSource(source, device=device, frame_ms=frame_ms)
    raise AudioSourceError(f"unknown backend {backend!r}")


def make_source(
    backend: str,
    source: int,
    *,
    device: str | None = None,
    frame_ms: int = 40,
    wav_path: str | None = None,
    wav_loop: bool = False,
    wav_delay: float = 0.0,
    wav_gain: float = 1.0,
) -> AudioSource:
    if backend == "wav":
        if not wav_path:
            raise AudioSourceError("the wav backend needs --wav-mic / --wav-speaker")
        from audio.wavfile import WavFileSource

        return WavFileSource(
            source,
            wav_path,
            frame_ms=frame_ms,
            loop=wav_loop,
            delay=wav_delay,
            gain=wav_gain,
        )

    if backend == "auto":
        if not has_hardware_capture():
            raise AudioSourceError(
                f"no audio capture backend for {sys.platform}; use --wav-mic / --wav-speaker "
                "to replay files instead"
            )
        return FallbackSource(
            [_build(name, source, device=device, frame_ms=frame_ms) for name in WINDOWS_BACKENDS]
        )

    return _build(backend, source, device=device, frame_ms=frame_ms)


def _list_impl(backend: str):
    if backend == "portaudio":
        from audio.portaudio import list_devices as impl
    elif backend == "soundcard":
        from audio.wasapi import list_devices as impl
    else:
        raise AudioSourceError(f"backend {backend!r} has no devices to list")
    return impl


def list_devices(backend: str) -> dict[str, list[str]]:
    """Enumerate capture devices, trying the backends in the same order as capture does."""
    if backend == "auto":
        if not has_hardware_capture():
            raise AudioSourceError(
                f"audio devices can only be enumerated on Windows (this is {sys.platform})"
            )
        candidates = WINDOWS_BACKENDS
    else:
        candidates = (backend,)

    failures: list[str] = []
    for name in candidates:
        try:
            return _list_impl(name)()
        except AudioSourceError as exc:
            failures.append(f"{name}: {exc}")
        except Exception as exc:  # a backend blowing up should not hide the other one
            failures.append(f"{name}: {exc}")
    raise AudioSourceError(" / ".join(failures) or "no devices found")
