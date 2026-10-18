"""The acoustic echo test on its own: loudness envelopes and their correlation."""

from __future__ import annotations

import numpy as np
from conftest import silence, speech

from echo import ENVELOPE_FRAME, EchoGate, EnergyTrack, envelope_correlation


def tracks(mic: bytes, speaker: bytes, offset: int = 0) -> tuple[EnergyTrack, EnergyTrack]:
    a, b = EnergyTrack(), EnergyTrack()
    # Fed in wire-sized pieces, which need not line up with the envelope's frames.
    for i in range(0, len(mic), 500):
        a.feed(mic[i : i + 500], offset + i // 2)
    for i in range(0, len(speaker), 500):
        b.feed(speaker[i : i + 500], offset + i // 2)
    return a, b


def test_levels_cover_what_arrived_and_nothing_else():
    track = EnergyTrack()
    track.feed(speech(100), 0)
    levels = track.levels(0, 10)
    assert np.isfinite(levels[:5]).all()
    assert np.isnan(levels[5:]).all()


def test_a_delayed_quieter_copy_correlates_and_reports_its_lag():
    speaker = silence(100) + speech(1600) + silence(500)
    delay = silence(120)
    echo = np.frombuffer(delay + speaker[: len(speaker) - len(delay)], dtype="<i2") * 0.1
    a, b = tracks(echo.astype("<i2").tobytes(), speaker, offset=48_000)
    match = envelope_correlation(a, b, 48_000 + 1600, 48_000 + 32_000)
    assert match is not None
    assert match.correlation > 0.9
    assert 80 <= match.lag_ms <= 160


def test_nothing_to_compare_against_when_the_speaker_is_silent():
    a, b = tracks(speech(2000), silence(2000))
    assert envelope_correlation(a, b, 0, 32_000) is None


def test_too_short_to_judge():
    a, b = tracks(speech(400), speech(400))
    assert envelope_correlation(a, b, 0, 6_400) is None


def test_a_restarted_timeline_forgets_old_frames():
    track = EnergyTrack()
    track.feed(speech(200), 0)
    track.reset()
    assert np.isnan(track.levels(0, 200 * 16 // ENVELOPE_FRAME)).all()


def test_a_copy_at_an_implausible_delay_is_not_an_echo():
    """Half a second late is not a room: only -100..+300 ms is searched, so an unrelated voice
    that happens to line up at some far-off delay is not taken for an echo."""
    speaker = silence(100) + speech(1600) + silence(1000)
    delay = silence(600)
    late = np.frombuffer(delay + speaker[: len(speaker) - len(delay)], dtype="<i2") * 0.1
    a, b = tracks(late.astype("<i2").tobytes(), speaker, offset=48_000)
    match = envelope_correlation(a, b, 48_000 + 11_200, 48_000 + 40_000)
    assert match is None or match.correlation < 0.7


# ---------------------------------------------------------------- the per-frame gate


def playing(seconds: float = 4.0) -> EnergyTrack:
    track = EnergyTrack()
    track.feed(speech(seconds * 1000), 0)
    return track


def test_the_gate_learns_the_echo_level_and_vetoes_frames_at_it():
    gate = EchoGate(playing(), warmup=20)
    # The meeting audio comes back 25 dB down, give or take.
    for frame in range(60):
        gate.is_echo(frame * ENVELOPE_FRAME, 50.0 + (frame % 5), 0.0)
    assert gate.threshold_db is not None and -27 < gate.threshold_db < -14
    assert gate.is_echo(70 * ENVELOPE_FRAME, 52.0, 0.0)
    # Your voice, much closer to the mic than the speakers are: kept.
    assert not gate.is_echo(71 * ENVELOPE_FRAME, 75.0, 0.0)


def test_the_gate_vetoes_nothing_until_it_is_armed():
    gate = EchoGate(playing(), warmup=20)
    verdicts = [gate.is_echo(f * ENVELOPE_FRAME, 50.0, 0.0, armed=False) for f in range(60)]
    assert not any(verdicts)
    assert gate.threshold_db is not None  # it learned all the same


def test_nothing_is_echo_while_the_meeting_is_silent():
    track = EnergyTrack()
    track.feed(silence(4000), 0)
    gate = EchoGate(track, warmup=1)
    assert not any(gate.is_echo(f * ENVELOPE_FRAME, 50.0, 0.0) for f in range(60))
    assert gate.threshold_db is None


def test_playing_fraction_is_how_much_of_a_stretch_the_meeting_audio_covers():
    track = EnergyTrack()
    track.feed(speech(2000) + silence(2000), 0)
    gate = EchoGate(track)
    assert gate.playing_fraction(0, 32_000, 0.0) == 1.0
    # Echo can arrive up to 300 ms late, so the first 300 ms after it stops still count.
    assert gate.playing_fraction(2 * 16_000, 4 * 16_000, 0.0) < 0.2
    assert 0.4 < gate.playing_fraction(16_000, 3 * 16_000, 0.0) <= 0.7
