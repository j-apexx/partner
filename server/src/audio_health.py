"""How much audio a client actually delivers, against how much time passes.

Both clients send audio continuously, silence included, so one second of wall time should
bring one second of audio. A client that cannot keep up delivers less, and nothing downstream
can tell: whisper transcribes what it is given, and the words that never arrived just read as
a bad transcript. Measured on a real interview, the desktop client's audio clock advanced 740s
over about 1,210s of wall time on an old laptop, and full 7-second utterances held about 4.5
words a second, which is too fast to be one person talking.

Two numbers per source tell the two kinds of loss apart:

* ``received`` -- samples that arrived, per sample of wall time;
* ``clock`` -- how far the frames' own sample index advanced, per sample of wall time.

A slow audio engine on the client (the case above) lowers both together: its clock runs slow,
so there is no gap to see. Frames dropped on the way -- the client's send queue on bad Wi-Fi --
lower ``received`` only, and show up as forward jumps in the index (``gaps``).
"""

from __future__ import annotations

from meeting_protocol import SAMPLE_INDEX_MODULUS, SAMPLE_RATE

#: Length of one measurement window. Long enough that a burst after a network stall averages
#: out, short enough to say when in the meeting it went wrong.
WINDOW_S = 30.0
#: A window with less audio than this, per second of wall time, is logged as slow.
SLOW_RATIO = 0.9
#: Windows kept for the record: two hours at 30s each.
MAX_WINDOWS = 240


class AudioClock:
    """One source's audio, measured against the server's monotonic clock."""

    def __init__(self, *, sample_rate: int = SAMPLE_RATE, window_s: float = WINDOW_S) -> None:
        self.sample_rate = sample_rate
        self.window_s = window_s
        self.frames = 0
        self.received = 0
        self.clock = 0
        self.gaps = 0
        self.gap_samples = 0
        #: Frames whose index went backwards: a client that restarted its count without saying.
        self.backsteps = 0
        self.slow_windows = 0
        #: ``(offset_s, received_ratio, clock_ratio)`` per finished window.
        self.windows: list[tuple[float, float, float]] = []
        self.first_at: float | None = None
        self.last_at: float | None = None
        self._next: int | None = None
        self._window_at: float | None = None
        self._window_received = 0
        self._window_clock = 0

    def feed(self, index: int, samples: int, now: float) -> None:
        """One frame of ``samples`` samples, stamped ``index``, arriving at ``now``."""
        if self.first_at is None:
            self.first_at = now
            self._window_at = now
        self.last_at = now
        self.frames += 1
        self.received += samples
        self._window_received += samples
        advance = samples
        if self._next is not None:
            jump = (index - self._next) % SAMPLE_INDEX_MODULUS
            if jump > SAMPLE_INDEX_MODULUS // 2:
                self.backsteps += 1
            elif jump > 0:
                self.gaps += 1
                self.gap_samples += jump
                advance += jump
        self.clock += advance
        self._window_clock += advance
        self._next = (index + samples) % SAMPLE_INDEX_MODULUS

    def restart(self) -> None:
        """The client reopened this source's device, so the next index may jump on purpose."""
        self._next = None

    def tick(self, now: float) -> tuple[float, float] | None:
        """Close the current window if it is due, and return its ``(received, clock)`` ratios."""
        if self._window_at is None or self.first_at is None:
            return None
        elapsed = now - self._window_at
        if elapsed < self.window_s:
            return None
        wall = elapsed * self.sample_rate
        received = self._window_received / wall
        clock = self._window_clock / wall
        if len(self.windows) < MAX_WINDOWS:
            offset = self._window_at - self.first_at
            self.windows.append((round(offset, 1), round(received, 3), round(clock, 3)))
        if received < SLOW_RATIO:
            self.slow_windows += 1
        self._window_at = now
        self._window_received = 0
        self._window_clock = 0
        return received, clock

    def summary(self) -> dict | None:
        """The whole connection for this source, for the record. None if nothing arrived."""
        if self.first_at is None or self.last_at is None:
            return None
        # To the last frame, not to "now": time after the client stopped sending is not audio
        # it failed to deliver. The first frame's own duration is the one sample of slack.
        wall_s = self.last_at - self.first_at
        received_s = self.received / self.sample_rate
        clock_s = self.clock / self.sample_rate
        return {
            "frames": self.frames,
            "wall_s": round(wall_s, 1),
            "received_s": round(received_s, 1),
            "clock_s": round(clock_s, 1),
            "received_ratio": round(received_s / wall_s, 3) if wall_s > 0 else None,
            "gaps": self.gaps,
            "gap_s": round(self.gap_samples / self.sample_rate, 1),
            "backsteps": self.backsteps,
            "slow_windows": self.slow_windows,
            "windows": [list(window) for window in self.windows],
        }
