"""Single-keypress input, alongside the live caption display.

``rich.live.Live`` owns stdout and this owns stdin, so the only thing the two share is the
terminal mode -- see :meth:`HotkeyReader.start` for why that has to be cbreak rather than raw.

Two implementations, because stdin is not selectable on Windows: POSIX hands the descriptor
to the event loop, Windows polls the console from a thread.
"""

from __future__ import annotations

import atexit
import contextlib
import logging
import os
import sys
import threading
import time
from collections.abc import Callable

logger = logging.getLogger(__name__)

#: Windows console poll interval. 33 Hz is imperceptible to a human finger and costs nothing.
_POLL_S = 0.03
#: Prefix bytes the Windows console emits before a function or arrow key, so a stray arrow
#: cannot be mistaken for a trigger.
_WIN_PREFIXES = ("\x00", "\xe0")


class HotkeyReader:
    """Calls ``on_key`` with each pressed character in ``keys``.

    ``on_key`` always runs on the event loop thread, so it may touch client state directly.
    """

    def __init__(
        self,
        loop,
        on_key: Callable[[str], None],
        *,
        keys: str,
        on_interrupt: Callable[[], None] | None = None,
    ) -> None:
        self._loop = loop
        self._on_key = on_key
        self._on_interrupt = on_interrupt
        self._keys = set(keys)
        self._started = False
        self._fd: int | None = None
        self._saved = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------ lifecycle

    def start(self) -> bool:
        """Returns False when stdin cannot be read, e.g. piped input or a WAV replay run."""
        if self._started or not self._keys:
            return self._started
        stdin = sys.stdin
        if stdin is None:
            return False
        try:
            if not stdin.isatty():
                return False
            fd = stdin.fileno()
        except (OSError, ValueError):  # pragma: no cover - detached stdin
            return False

        try:
            if sys.platform == "win32":
                self._start_windows()
            else:
                self._start_posix(fd)
        except Exception:  # pragma: no cover - unusual terminal
            logger.debug("could not start the hotkey reader", exc_info=True)
            self.stop()
            return False

        self._started = True
        # Belt and braces: if the process dies on an unhandled exception, a `finally` further
        # up never runs and the candidate is left mid-interview in a shell with no echo and
        # no line editing.
        atexit.register(self.stop)
        return True

    def stop(self) -> None:
        if not self._started:
            return
        self._started = False
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=_POLL_S * 10)
            self._thread = None
        if self._fd is not None:
            import termios

            with contextlib.suppress(Exception):
                self._loop.remove_reader(self._fd)
            if self._saved is not None:
                with contextlib.suppress(Exception):
                    termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved)
            self._fd = None
            self._saved = None

    # ------------------------------------------------------------------ posix

    def _start_posix(self, fd: int) -> None:
        import termios
        import tty

        # cbreak, not raw, for two reasons. It clears only ECHO and ICANON, so:
        #
        # * ISIG stays on, which means Ctrl-C still raises SIGINT and the client's existing
        #   signal handler (and its double-press abort) keeps working untouched;
        # * OPOST/ONLCR stay on, so every "\n" Rich writes still maps to "\r\n". With OPOST
        #   cleared the whole live display stair-steps diagonally across the terminal.
        self._saved = termios.tcgetattr(fd)
        tty.setcbreak(fd)
        self._fd = fd
        self._loop.add_reader(fd, self._readable)

    def _readable(self) -> None:
        assert self._fd is not None
        try:
            data = os.read(self._fd, 64)
        except (BlockingIOError, InterruptedError):  # pragma: no cover
            return
        except OSError:  # pragma: no cover - descriptor went away
            self.stop()
            return
        for char in data.decode("utf-8", "replace"):
            self._dispatch(char)

    # ------------------------------------------------------------------ windows

    def _start_windows(self) -> None:  # pragma: no cover - exercised on Windows only
        import msvcrt  # noqa: F401  (imported here to fail fast on a non-Windows host)

        self._stop.clear()
        self._thread = threading.Thread(target=self._poll_windows, name="hotkeys", daemon=True)
        self._thread.start()

    def _poll_windows(self) -> None:  # pragma: no cover - exercised on Windows only
        import msvcrt

        # Polling rather than a blocking getwch(): a blocking read cannot be interrupted at
        # shutdown, so even a daemon thread sits on the console input queue and can swallow
        # the first keystroke the user's shell should have received after we exit.
        while not self._stop.is_set():
            if not msvcrt.kbhit():
                time.sleep(_POLL_S)
                continue
            char = msvcrt.getwch()
            if char in _WIN_PREFIXES:
                if msvcrt.kbhit():
                    msvcrt.getwch()  # discard the scan code that follows
                continue
            self._loop.call_soon_threadsafe(self._dispatch, char)

    # ------------------------------------------------------------------ dispatch

    def _dispatch(self, char: str) -> None:
        # Defensive: covers a terminal where ISIG is somehow off, so Ctrl-C still quits.
        if char == "\x03":
            if self._on_interrupt is not None:
                self._on_interrupt()
            return
        if char in self._keys:
            self._on_key(char)
