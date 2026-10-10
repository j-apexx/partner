"""The capture abstraction.

Everything platform-specific lives behind :class:`AudioSource`. Sources are *blocking* and are
driven from their own thread, because that is the shape every host audio API offers.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


class AudioSourceError(RuntimeError):
    """Capture failed in a way the caller should report."""


class DeviceUnavailable(AudioSourceError):
    """The device does not exist, or is held exclusively by another application."""


class DeviceChanged(AudioSourceError):
    """The device went away or was switched (headphones unplugged, default output changed).

    The orchestrator reopens the source and tells the server to restart the stream.
    """


@runtime_checkable
class AudioSource(Protocol):
    #: meeting_protocol.SOURCE_MIC or SOURCE_SPEAKER
    source: int
    #: Human-readable device description, for the startup banner.
    name: str

    def open(self) -> None: ...

    def read(self) -> bytes:
        """Block for roughly one frame and return 16 kHz mono int16 LE PCM.

        Must return promptly even when the device is idle -- silence has to reach the server's
        VAD, otherwise the in-progress utterance never ends. Returning ``b""`` is allowed.
        """
        ...

    def close(self) -> None: ...
