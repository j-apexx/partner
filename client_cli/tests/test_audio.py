from __future__ import annotations

import wave

import numpy as np
import pytest

from audio import AudioSourceError, make_source
from audio.resample import FrameConverter, downmix, float_to_int16
from audio.wavfile import WavFileSource
from meeting_protocol import SAMPLE_RATE, SOURCE_MIC, frame_bytes


def write_wav(path, data: np.ndarray, rate: int, channels: int) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(data.astype("<i2").tobytes())


def ramp(n: int, channels: int = 1) -> np.ndarray:
    base = (np.arange(n) % 1000 - 500) * 20
    if channels == 1:
        return base
    return np.stack([base] * channels, axis=1).reshape(-1)


# ---------------------------------------------------------------- downmix


def test_downmix_averages_every_channel():
    # Dialogue can live only in the centre channel of a virtual-surround device, so an L+R
    # mix would drop it entirely.
    interleaved = np.array([0, 0, 3000, 0, 0, 0], dtype="<i2")  # 6ch frame, centre only
    mono = downmix(interleaved.tobytes(), 6)
    assert mono.shape == (1,)
    assert mono[0] == 500


def test_downmix_does_not_overflow():
    loud = np.full(8, 32000, dtype="<i2")
    mono = downmix(loud.tobytes(), 2)
    assert np.all(mono == 32000)


def test_downmix_passthrough_for_mono():
    data = np.array([1, -2, 3], dtype="<i2")
    assert np.array_equal(downmix(data.tobytes(), 1), data)


def test_float_to_int16_clips():
    out = float_to_int16(np.array([0.0, 1.0, -1.0, 2.0, -2.0], dtype=np.float32))
    assert out.tolist() == [0, 32767, -32767, 32767, -32767]


# ---------------------------------------------------------------- resampling


def test_converter_is_passthrough_at_the_wire_format():
    converter = FrameConverter(SAMPLE_RATE, 1)
    assert converter.passthrough
    data = np.array([5, -5], dtype="<i2").tobytes()
    assert converter.convert(data) == data


def test_streaming_resample_has_no_chunk_boundary_discontinuity():
    """The reason FrameConverter holds a ResampleStream instead of calling soxr.resample().

    A one-shot resampler resets its polyphase filter per call, so chunked input comes out
    with a step at every boundary and a drifting length.
    """
    import soxr

    rate = 48000
    t = np.arange(rate) / rate
    signal = (np.sin(2 * np.pi * 440 * t) * 12000).astype(np.int16)

    reference = soxr.resample(signal, rate, SAMPLE_RATE, quality="HQ")

    converter = FrameConverter(rate, 1)
    chunk = int(rate * 0.04)
    streamed = b"".join(
        converter.convert(signal[i : i + chunk].tobytes()) for i in range(0, len(signal), chunk)
    )
    streamed += converter.flush()
    out = np.frombuffer(streamed, dtype="<i2")

    # Same length (within the filter's latency) and the same samples.
    assert abs(len(out) - len(reference)) <= 64
    n = min(len(out), len(reference)) - 64
    assert np.allclose(out[:n], reference[:n], atol=80)


def test_stereo_48k_downmixes_and_resamples():
    converter = FrameConverter(48000, 2)
    frames = 480  # 10 ms at 48 kHz
    data = np.zeros(frames * 2, dtype="<i2")

    # Per-chunk output length varies, and the first chunk can even be empty while the
    # filter fills -- callers must never assume a fixed frame size back.
    assert converter.convert(data.tobytes()) == b""

    total = sum(len(converter.convert(data.tobytes())) for _ in range(9))
    total += len(converter.flush())
    # 100 ms of 48 kHz stereo in, ~160 mono samples per 10 ms out.
    assert 1500 <= total // 2 <= 1700


# ---------------------------------------------------------------- wav source


def test_wav_source_emits_wire_frames(tmp_path):
    path = tmp_path / "mono16k.wav"
    write_wav(path, ramp(SAMPLE_RATE), SAMPLE_RATE, 1)
    src = WavFileSource(SOURCE_MIC, path, frame_ms=40, realtime=False)
    src.open()
    try:
        frame = src.read()
        assert len(frame) == frame_bytes(40)
    finally:
        src.close()


def test_wav_source_resamples_48k_stereo(tmp_path):
    path = tmp_path / "stereo48k.wav"
    write_wav(path, ramp(48000, 2), 48000, 2)
    src = WavFileSource(SOURCE_MIC, path, frame_ms=40, realtime=False)
    src.open()
    try:
        total = 0
        for _ in range(25):
            total += len(src.read()) // 2
        # One second of 48 kHz stereo becomes ~16000 mono samples at the wire rate.
        assert 15000 <= total <= 16200
    finally:
        src.close()


def test_wav_source_emits_silence_after_the_file_ends(tmp_path):
    path = tmp_path / "short.wav"
    write_wav(path, ramp(1600), SAMPLE_RATE, 1)  # 100 ms
    src = WavFileSource(SOURCE_MIC, path, frame_ms=40, realtime=False)
    src.open()
    try:
        for _ in range(4):
            src.read()
        assert src.exhausted
        # Silence has to keep flowing so the server's VAD can close the last utterance.
        tail = src.read()
        assert tail == b"\x00" * frame_bytes(40)
    finally:
        src.close()


def test_wav_source_loops(tmp_path):
    path = tmp_path / "short.wav"
    write_wav(path, ramp(1600), SAMPLE_RATE, 1)
    src = WavFileSource(SOURCE_MIC, path, frame_ms=40, loop=True, realtime=False)
    src.open()
    try:
        for _ in range(20):
            src.read()
        assert not src.exhausted
    finally:
        src.close()


def test_wav_source_applies_gain(tmp_path):
    path = tmp_path / "mono16k.wav"
    write_wav(path, np.full(1600, 10000), SAMPLE_RATE, 1)
    quiet = WavFileSource(SOURCE_MIC, path, frame_ms=40, gain=0.4, realtime=False)
    quiet.open()
    try:
        samples = np.frombuffer(quiet.read(), dtype="<i2")
        assert np.allclose(samples, 4000, atol=2)
    finally:
        quiet.close()


def test_wav_source_rejects_non_16_bit(tmp_path):
    path = tmp_path / "eight.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(1)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(b"\x00" * 100)
    src = WavFileSource(SOURCE_MIC, path, realtime=False)
    with pytest.raises(AudioSourceError):
        src.open()


def test_wav_source_reports_a_missing_file(tmp_path):
    src = WavFileSource(SOURCE_MIC, tmp_path / "nope.wav")
    with pytest.raises(AudioSourceError):
        src.open()


def test_wav_source_paces_in_real_time(tmp_path):
    import time

    path = tmp_path / "mono16k.wav"
    write_wav(path, ramp(SAMPLE_RATE), SAMPLE_RATE, 1)
    src = WavFileSource(SOURCE_MIC, path, frame_ms=40, realtime=True)
    src.open()
    try:
        started = time.monotonic()
        for _ in range(5):
            src.read()
        assert time.monotonic() - started >= 0.15
    finally:
        src.close()


# ---------------------------------------------------------------- factory


def test_wav_backend_needs_a_path():
    with pytest.raises(AudioSourceError):
        make_source("wav", SOURCE_MIC)


def test_unknown_backend_is_rejected():
    with pytest.raises(AudioSourceError):
        make_source("nonsense", SOURCE_MIC)
