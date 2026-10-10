"""Downmix + resample native capture audio to the 16 kHz mono wire format."""

from __future__ import annotations

import numpy as np

from meeting_protocol import SAMPLE_RATE


def downmix(data: bytes | np.ndarray, channels: int) -> np.ndarray:
    """Average all channels of interleaved int16 audio into mono.

    Averaging *every* channel rather than taking L+R matters: some headsets expose virtual
    7.1 surround where speech sits in the centre channel, which an L+R mix throws away.
    """
    samples = data if isinstance(data, np.ndarray) else np.frombuffer(data, dtype="<i2")
    if channels <= 1:
        return samples
    usable = (samples.size // channels) * channels
    frames = samples[:usable].reshape(-1, channels)
    # int32 accumulation: summing int16 channels overflows.
    return frames.astype(np.int32).mean(axis=1).round().astype(np.int16)


class FrameConverter:
    """Stateful converter from a device's native format to the wire format.

    Stateful is the whole point. ``soxr.resample`` (like ``scipy.signal.resample_poly``) is a
    one-shot call that resets the polyphase filter each time, so calling it per 40 ms chunk
    puts a discontinuity at every chunk boundary and lets the output length drift.
    ``ResampleStream`` carries the filter state across chunks.
    """

    def __init__(self, in_rate: int, channels: int, quality: str = "HQ") -> None:
        self.in_rate = in_rate
        self.channels = channels
        self._stream = None
        if in_rate != SAMPLE_RATE:
            import soxr

            self._stream = soxr.ResampleStream(
                in_rate, SAMPLE_RATE, 1, dtype="int16", quality=quality
            )

    @property
    def passthrough(self) -> bool:
        return self._stream is None and self.channels <= 1

    def convert(self, data: bytes | np.ndarray) -> bytes:
        mono = downmix(data, self.channels)
        if self._stream is None:
            return mono.tobytes()
        # Output length varies per chunk -- never assume it is fixed.
        return np.ascontiguousarray(self._stream.resample_chunk(mono)).tobytes()

    def flush(self) -> bytes:
        if self._stream is None:
            return b""
        tail = self._stream.resample_chunk(np.zeros(0, dtype=np.int16), last=True)
        return np.ascontiguousarray(tail).tobytes()


def float_to_int16(data: np.ndarray) -> np.ndarray:
    """Convert float32 [-1, 1] capture buffers to int16, clipping rather than wrapping."""
    scaled = np.clip(data, -1.0, 1.0) * 32767.0
    return scaled.astype(np.int16)
