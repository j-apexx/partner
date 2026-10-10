"""Fallback Windows capture via ``pyaudiowpatch`` (PortAudio with the WASAPI loopback patch).

Used with ``--backend portaudio`` when a driver's mix format upsets the soundcard backend.
Two differences from that backend we have to compensate for here:

* the stream must be opened at the device's **native** rate and channel count, so we do the
  downmix and the 48 k -> 16 k resample ourselves;
* PortAudio does not synthesise silence for an idle render endpoint, so a loopback stream
  simply stops delivering callbacks when nothing is playing. :meth:`read` fills the gap with
  zeros, otherwise the server's VAD would never see the end of an utterance.
"""

from __future__ import annotations

import logging
import queue

from audio.base import AudioSourceError, DeviceChanged, DeviceUnavailable
from audio.resample import FrameConverter
from meeting_protocol import SOURCE_SPEAKER, frame_bytes

logger = logging.getLogger(__name__)

#: Deliver silence if the device has not produced a buffer for this many frame periods.
IDLE_FRAME_MULTIPLE = 3


def _pyaudio():
    try:
        import pyaudiowpatch
    except Exception as exc:  # pragma: no cover - platform dependent
        raise AudioSourceError(
            "the portaudio backend needs pyaudiowpatch: install with "
            "`uv sync --extra portaudio` on Windows"
        ) from exc
    return pyaudiowpatch


class PortAudioSource:
    def __init__(self, source: int, *, device: str | None = None, frame_ms: int = 40) -> None:
        self.source = source
        self.name = "unopened"
        self._device_hint = device
        self._frame_ms = frame_ms
        self._pa = None
        self._stream = None
        self._converter: FrameConverter | None = None
        self._queue: queue.Queue[bytes] = queue.Queue(maxsize=64)

    def _resolve(self, pa):
        pyaudio = _pyaudio()
        try:
            if self.source == SOURCE_SPEAKER:
                if self._device_hint:
                    for info in pa.get_loopback_device_info_generator():
                        if self._device_hint.lower() in str(info["name"]).lower():
                            return info, f"loopback: {info['name']}"
                    raise DeviceUnavailable(f"no loopback device matching {self._device_hint!r}")
                info = pa.get_default_wasapi_loopback()
                return info, f"loopback: {info['name']}"
            if self._device_hint:
                for info in pa.get_device_info_generator_by_host_api(
                    host_api_type=pyaudio.paWASAPI
                ):
                    if (
                        info["maxInputChannels"] > 0
                        and self._device_hint.lower() in str(info["name"]).lower()
                    ):
                        return info, f"mic: {info['name']}"
                raise DeviceUnavailable(f"no input device matching {self._device_hint!r}")
            info = pa.get_default_wasapi_device(d_in=True)
            return info, f"mic: {info['name']}"
        except LookupError as exc:
            raise DeviceUnavailable(
                "Windows reports no loopback counterpart for the default output device"
            ) from exc
        except OSError as exc:
            raise DeviceUnavailable(f"WASAPI unavailable: {exc}") from exc

    def open(self) -> None:
        pyaudio = _pyaudio()
        pa = pyaudio.PyAudio()
        try:
            info, label = self._resolve(pa)
            rate = int(info["defaultSampleRate"])
            channels = int(info["maxInputChannels"])
            self._converter = FrameConverter(rate, channels)
            native_frames = max(1, round(self._frame_ms * rate / 1000))
            stream = pa.open(
                format=pyaudio.paInt16,
                channels=channels,
                rate=rate,
                input=True,
                input_device_index=int(info["index"]),
                frames_per_buffer=native_frames,
                stream_callback=self._callback,
            )
        except Exception:
            pa.terminate()
            raise
        self._pa = pa
        self._stream = stream
        self.name = f"{label} ({rate} Hz, {channels}ch)"
        logger.info("opened %s", self.name)

    def _callback(self, in_data, frame_count, time_info, status):  # noqa: ANN001, ARG002
        pyaudio = _pyaudio()
        try:
            self._queue.put_nowait(in_data)
        except queue.Full:
            pass  # the sender is behind; stale audio is worthless
        return (None, pyaudio.paContinue)

    def read(self) -> bytes:
        if self._stream is None or self._converter is None:
            raise AudioSourceError("source is not open")
        timeout = self._frame_ms * IDLE_FRAME_MULTIPLE / 1000
        try:
            raw = self._queue.get(timeout=timeout)
        except queue.Empty:
            if not self._stream.is_active():
                raise DeviceChanged(f"{self.name}: stream stopped") from None
            # Idle render endpoint: manufacture the silence PortAudio will not give us.
            return b"\x00" * frame_bytes(self._frame_ms)
        return self._converter.convert(raw)

    def close(self) -> None:
        stream, pa, self._stream, self._pa = self._stream, self._pa, None, None
        if stream is not None:
            try:
                stream.stop_stream()
                stream.close()
            except Exception:  # pragma: no cover
                logger.debug("error closing stream", exc_info=True)
        if pa is not None:
            try:
                pa.terminate()
            except Exception:  # pragma: no cover
                logger.debug("error terminating portaudio", exc_info=True)


def list_devices() -> dict[str, list[str]]:
    pyaudio = _pyaudio()
    out: dict[str, list[str]] = {}
    with pyaudio.PyAudio() as pa:
        out["loopback devices (source for 'They')"] = [
            f"{info['name']}  [{int(info['defaultSampleRate'])} Hz, {info['maxInputChannels']}ch]"
            for info in pa.get_loopback_device_info_generator()
        ]
        mics = []
        for info in pa.get_device_info_generator_by_host_api(host_api_type=pyaudio.paWASAPI):
            if info["maxInputChannels"] > 0 and not info.get("isLoopbackDevice"):
                mics.append(f"{info['name']}  [{int(info['defaultSampleRate'])} Hz]")
        out["microphones (source for 'You')"] = mics
    return out
