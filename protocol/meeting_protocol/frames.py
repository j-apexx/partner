"""Binary audio frame encoding for the meeting-support WebSocket protocol."""

from __future__ import annotations

import struct
from typing import NamedTuple

#: Everything on the wire is 16 kHz mono signed 16-bit little-endian PCM.
SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2

#: Microphone -- the local user, rendered as "You:".
SOURCE_MIC = 0
#: System output / speaker loopback -- the remote participants, rendered as "They:".
SOURCE_SPEAKER = 1

SOURCE_LABELS = {SOURCE_MIC: "You", SOURCE_SPEAKER: "They"}
SOURCE_NAMES = {SOURCE_MIC: "mic", SOURCE_SPEAKER: "speaker"}
SOURCE_BY_NAME = {name: source for source, name in SOURCE_NAMES.items()}

PROTOCOL_VERSION = 1

_HEADER = struct.Struct("<BBHI")
HEADER_SIZE = _HEADER.size  # 8
#: sample_index is a uint32: it wraps after ~74.5 hours of audio per source.
SAMPLE_INDEX_MODULUS = 1 << 32


class AudioFrame(NamedTuple):
    source: int
    sample_index: int
    pcm: memoryview


class ProtocolError(ValueError):
    """Raised when a peer sends a frame we cannot interpret."""


def encode_audio_frame(source: int, sample_index: int, pcm: bytes) -> bytes:
    """Prefix ``pcm`` with the 8-byte audio frame header.

    ``sample_index`` is taken modulo 2**32 so callers can keep a monotonically growing counter.
    """
    if source not in SOURCE_LABELS:
        raise ProtocolError(f"unknown source {source!r}")
    if len(pcm) % BYTES_PER_SAMPLE:
        raise ProtocolError(f"pcm payload must be a whole number of samples, got {len(pcm)} bytes")
    header = _HEADER.pack(PROTOCOL_VERSION, source, 0, sample_index % SAMPLE_INDEX_MODULUS)
    return header + pcm


def decode_audio_frame(data: bytes) -> AudioFrame:
    """Parse a binary audio frame.

    The payload is returned as a ``memoryview`` onto ``data`` -- no copy. Raises
    :class:`ProtocolError` rather than silently desynchronising if anything is off, which is
    what keeps a frame boundary landing mid-sample from corrupting every later frame.
    """
    if len(data) < HEADER_SIZE:
        raise ProtocolError(f"frame shorter than header: {len(data)} bytes")
    version, source, reserved, sample_index = _HEADER.unpack_from(data, 0)
    if version != PROTOCOL_VERSION:
        raise ProtocolError(f"unsupported protocol version {version}")
    if source not in SOURCE_LABELS:
        raise ProtocolError(f"unknown source {source}")
    if reserved != 0:
        raise ProtocolError(f"reserved header field must be 0, got {reserved}")
    payload = memoryview(data)[HEADER_SIZE:]
    if len(payload) % BYTES_PER_SAMPLE:
        raise ProtocolError(f"payload must be a whole number of samples, got {len(payload)} bytes")
    return AudioFrame(source=source, sample_index=sample_index, pcm=payload)


def samples_to_seconds(samples: int) -> float:
    return samples / SAMPLE_RATE


def seconds_to_samples(seconds: float) -> int:
    return int(round(seconds * SAMPLE_RATE))


def ms_to_samples(ms: float) -> int:
    return int(round(ms * SAMPLE_RATE / 1000))


def frame_bytes(ms: float) -> int:
    """Byte length of an ``ms``-long frame of wire audio."""
    return ms_to_samples(ms) * BYTES_PER_SAMPLE
