"""AudioClock: how much audio a client delivers against how much time passes."""

from __future__ import annotations

from audio_health import SLOW_RATIO, AudioClock
from meeting_protocol import SAMPLE_INDEX_MODULUS

FRAME = 320  # 20 ms at 16 kHz


def run(clock: AudioClock, seconds: float, *, rate: float = 1.0, keep=lambda n: True) -> float:
    """Feed ``seconds`` of wall time in which the client's clock runs at ``rate``.

    ``keep`` decides which frames arrive; a dropped frame still advances the client's index.
    Returns the wall time reached.
    """
    frames = int(seconds * 50 * rate)
    step = (FRAME / 16000) / rate
    now = 0.0
    for n in range(frames):
        if keep(n):
            clock.feed(n * FRAME, FRAME, now)
        now += step
    return now


def test_a_client_that_keeps_up_delivers_real_time():
    clock = AudioClock(window_s=10)
    now = run(clock, 30)
    received, advanced = clock.tick(now)
    assert received > 0.99 and advanced > 0.99
    summary = clock.summary()
    assert summary["received_ratio"] > 0.99
    assert summary["gaps"] == 0
    assert clock.slow_windows == 0


def test_a_slow_audio_clock_lowers_both_numbers_and_leaves_no_gaps():
    """The real interview: the client's audio engine ran at about 0.6x."""
    clock = AudioClock(window_s=10)
    end = 0.0
    while end < 60:
        end = run_until(clock, end, 10, rate=0.6)
        ratios = clock.tick(end)
        assert ratios is not None
        received, advanced = ratios
        assert abs(received - 0.6) < 0.02
        assert abs(advanced - 0.6) < 0.02
    summary = clock.summary()
    assert summary["gaps"] == 0
    assert abs(summary["received_ratio"] - 0.6) < 0.02
    assert clock.slow_windows == len(clock.windows) > 0


def run_until(clock: AudioClock, start: float, seconds: float, *, rate: float) -> float:
    """Like `run`, continuing a timeline from ``start``."""
    step = (FRAME / 16000) / rate
    index = clock._next or 0
    now = start
    while now < start + seconds:
        clock.feed(index, FRAME, now)
        index += FRAME
        now += step
    return now


def test_dropped_frames_show_as_gaps_with_the_clock_still_on_time():
    clock = AudioClock(window_s=10)
    now = run(clock, 10, keep=lambda n: n % 4 != 0)
    received, advanced = clock.tick(now + 0.05)
    assert received < SLOW_RATIO
    assert advanced > 0.98
    assert clock.gaps > 0
    assert clock.summary()["gap_s"] > 2


def test_a_device_restart_is_not_a_gap():
    clock = AudioClock()
    clock.feed(0, FRAME, 0.0)
    clock.restart()
    clock.feed(10 * 16000, FRAME, 0.02)
    assert clock.gaps == 0


def test_the_index_wrapping_round_is_not_a_backstep():
    clock = AudioClock()
    clock.feed(SAMPLE_INDEX_MODULUS - FRAME, FRAME, 0.0)
    clock.feed(0, FRAME, 0.02)
    assert (clock.gaps, clock.backsteps) == (0, 0)


def test_no_window_closes_early_and_nothing_is_summarised_before_audio():
    clock = AudioClock(window_s=30)
    assert clock.summary() is None
    assert clock.tick(100.0) is None
    clock.feed(0, FRAME, 0.0)
    assert clock.tick(29.0) is None
