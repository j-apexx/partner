"""Audio capture backends."""

from __future__ import annotations

import sys

from audio.base import (
    AudioSource,
    AudioSourceError,
    DeviceChanged,
    DeviceUnavailable,
)

__all__ = [
    "AudioSource",
    "AudioSourceError",
    "DeviceChanged",
    "DeviceUnavailable",
    "default_backend",
    "list_devices",
    "make_source",
]


def default_backend() -> str:
    return "soundcard" if sys.platform == "win32" else "wav"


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
    if backend == "soundcard":
        from audio.wasapi import SoundcardSource

        return SoundcardSource(source, device=device, frame_ms=frame_ms)
    if backend == "portaudio":
        from audio.portaudio import PortAudioSource

        return PortAudioSource(source, device=device, frame_ms=frame_ms)
    raise AudioSourceError(f"unknown backend {backend!r}")


def list_devices(backend: str) -> dict[str, list[str]]:
    if backend == "portaudio":
        from audio.portaudio import list_devices as impl
    elif backend == "soundcard":
        from audio.wasapi import list_devices as impl
    else:
        raise AudioSourceError(f"backend {backend!r} has no devices to list")
    return impl()
