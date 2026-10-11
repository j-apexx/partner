"""Client configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass

from meeting_protocol import SOURCE_MIC, SOURCE_SPEAKER

DEFAULT_SERVER = os.environ.get("MS_SERVER", "ws://127.0.0.1:8000/v1/stream")


@dataclass
class ClientConfig:
    server: str = DEFAULT_SERVER
    language: str | None = os.environ.get("MS_LANGUAGE", "en")
    backend: str = "auto"
    #: Smaller frames mean less buffering before audio leaves the machine. The streaming
    #: caption model decodes every 160ms, so 20ms frames cost nothing but latency saved.
    frame_ms: int = 20

    enable_mic: bool = True
    enable_speaker: bool = True
    mic_device: str | None = None
    speaker_device: str | None = None

    wav_mic: str | None = None
    wav_speaker: str | None = None
    wav_loop: bool = False
    #: Offset the mic replay so the two test streams interleave instead of overlapping exactly.
    mic_delay: float = 0.0
    mic_gain: float = 1.0

    plain: bool = False
    record_dir: str | None = None
    verbose: bool = False

    #: Audio retained while disconnected, then dropped oldest-first. Buffering a whole outage
    #: would both OOM the laptop and deliver minutes of useless stale meeting audio on
    #: reconnect.
    buffer_ms: int = 2000
    reconnect_max_s: float = 30.0
    #: After a WAV source runs out, keep sending silence this long so the server's VAD closes
    #: the final utterance before we say goodbye.
    wav_tail_ms: int = 1500

    def sources(self) -> list[int]:
        out: list[int] = []
        if self.enable_mic:
            out.append(SOURCE_MIC)
        if self.enable_speaker:
            out.append(SOURCE_SPEAKER)
        return out

    def wav_for(self, source: int) -> str | None:
        return self.wav_mic if source == SOURCE_MIC else self.wav_speaker

    def device_for(self, source: int) -> str | None:
        return self.mic_device if source == SOURCE_MIC else self.speaker_device

    def backend_for(self, source: int) -> str:
        """Per-source backend: a WAV path overrides the hardware backend for that source.

        ``auto`` is passed through for ``make_source`` to resolve, so there is exactly one
        place that knows which backends exist on which platform.
        """
        return "wav" if self.wav_for(source) else self.backend


@dataclass
class SessionStats:
    finals: int = 0
    partials: int = 0
    dropped_frames: int = 0
    reconnects: int = 0
    #: Last WebSocket keepalive round-trip, in seconds. On a remote server this can easily
    #: dominate the transcription latency, so it is worth seeing.
    rtt: float = 0.0
