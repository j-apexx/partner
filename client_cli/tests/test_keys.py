from __future__ import annotations

import asyncio
import os
import sys

import pytest

from keys import HotkeyReader

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="the POSIX reader; the Windows one needs a real console"
)


class _PtyStdin:
    """Just enough of a file object for HotkeyReader to accept it as a terminal."""

    def __init__(self, fd: int) -> None:
        self._fd = fd

    def isatty(self) -> bool:
        return True

    def fileno(self) -> int:
        return self._fd


class _NotATerminal:
    def isatty(self) -> bool:
        return False

    def fileno(self) -> int:  # pragma: no cover - never reached
        return 0


async def test_a_keypress_reaches_the_callback(monkeypatch):
    master, slave = os.openpty()
    seen: list[str] = []
    reader = HotkeyReader(asyncio.get_running_loop(), seen.append, keys="?")
    try:
        monkeypatch.setattr(sys, "stdin", _PtyStdin(slave))
        assert reader.start() is True
        os.write(master, b"?")
        await asyncio.sleep(0.05)
        assert seen == ["?"]
    finally:
        reader.stop()
        os.close(master)
        os.close(slave)


async def test_keys_we_do_not_bind_are_ignored(monkeypatch):
    master, slave = os.openpty()
    seen: list[str] = []
    reader = HotkeyReader(asyncio.get_running_loop(), seen.append, keys="?")
    try:
        monkeypatch.setattr(sys, "stdin", _PtyStdin(slave))
        assert reader.start() is True
        os.write(master, b"abc?xyz?")
        await asyncio.sleep(0.05)
        assert seen == ["?", "?"]
    finally:
        reader.stop()
        os.close(master)
        os.close(slave)


async def test_ctrl_c_never_looks_like_a_hotkey(monkeypatch):
    """Through a real terminal the byte never arrives at all -- ISIG eats it.

    That is the whole reason the reader uses cbreak rather than raw mode: Ctrl-C keeps
    raising SIGINT, so the client's existing signal handler and its double-press abort go on
    working. This checks the consequence, that no key callback fires.
    """
    master, slave = os.openpty()
    seen: list[str] = []
    reader = HotkeyReader(asyncio.get_running_loop(), seen.append, keys="?\x03")
    try:
        monkeypatch.setattr(sys, "stdin", _PtyStdin(slave))
        assert reader.start() is True
        os.write(master, b"\x03?")
        await asyncio.sleep(0.05)
        assert seen == ["?"]
    finally:
        reader.stop()
        os.close(master)
        os.close(slave)


async def test_a_raw_ctrl_c_byte_routes_to_the_interrupt_handler():
    """The defensive branch, for a terminal that somehow has ISIG off.

    Driven directly: a well-behaved pty cannot deliver this byte, which is the point.
    """
    interrupts: list[int] = []
    reader = HotkeyReader(
        asyncio.get_running_loop(),
        lambda _c: pytest.fail("Ctrl-C must not look like a hotkey"),
        keys="?",
        on_interrupt=lambda: interrupts.append(1),
    )
    reader._dispatch("\x03")
    assert interrupts == [1]


async def test_the_terminal_mode_is_restored(monkeypatch):
    """Leaving a shell with no echo and no line editing mid-interview is unacceptable."""
    import termios

    master, slave = os.openpty()
    reader = HotkeyReader(asyncio.get_running_loop(), lambda _c: None, keys="?")
    try:
        monkeypatch.setattr(sys, "stdin", _PtyStdin(slave))
        before = termios.tcgetattr(slave)
        assert reader.start() is True
        assert termios.tcgetattr(slave) != before  # cbreak actually took effect
        reader.stop()
        assert termios.tcgetattr(slave) == before
    finally:
        reader.stop()
        os.close(master)
        os.close(slave)


async def test_stop_is_idempotent(monkeypatch):
    master, slave = os.openpty()
    reader = HotkeyReader(asyncio.get_running_loop(), lambda _c: None, keys="?")
    try:
        monkeypatch.setattr(sys, "stdin", _PtyStdin(slave))
        reader.start()
        reader.stop()
        reader.stop()
    finally:
        os.close(master)
        os.close(slave)


async def test_a_non_terminal_stdin_disables_the_hotkey(monkeypatch):
    """The WAV-replay and piped-output workflows have no terminal to read from."""
    monkeypatch.setattr(sys, "stdin", _NotATerminal())
    reader = HotkeyReader(asyncio.get_running_loop(), lambda _c: None, keys="?")
    assert reader.start() is False
    reader.stop()


async def test_no_bound_keys_disables_the_hotkey(monkeypatch):
    master, slave = os.openpty()
    try:
        monkeypatch.setattr(sys, "stdin", _PtyStdin(slave))
        reader = HotkeyReader(asyncio.get_running_loop(), lambda _c: None, keys="")
        assert reader.start() is False
    finally:
        os.close(master)
        os.close(slave)
