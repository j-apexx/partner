"""Transcript output.

Two renderers. ``plain`` writes one line per final transcript and nothing else, so it can be
piped or redirected. ``rich`` adds a live caption region at the bottom of the terminal, above
which finals scroll:

    They: so the migration is scheduled for next Tuesday     <- final, accurate
    You:  can we push that to                                <- committed, settled
          Thursday                                           <- tentative, still moving

Committed text is shown normally and the tentative tail dimmer, so the part of the caption
that is still liable to be rewritten is visibly distinct from the part that is not.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from typing import Protocol

from meeting_protocol import SOURCE_LABELS, SOURCE_MIC, SOURCE_SPEAKER

#: Drop a provisional line that has not been updated for this long. Partials are normally
#: replaced by their final, but an utterance the server discards as too short never produces
#: one, and a stale line on screen is worse than no line.
PARTIAL_TTL = 5.0

_STYLES = {SOURCE_MIC: "bold cyan", SOURCE_SPEAKER: "bold magenta"}

#: Green, so a suggested answer is never mistaken at a glance for something that was said.
_ANSWER_STYLE = "bold green"


def label(source: int) -> str:
    return SOURCE_LABELS.get(source, f"src{source}")


class Renderer(Protocol):
    def final(self, source: int, text: str) -> None: ...
    def partial(self, source: int, text: str, committed: str = "") -> None: ...
    def status(self, text: str) -> None: ...
    def notice(self, text: str) -> None: ...
    def warning(self, text: str) -> None: ...
    def error(self, text: str) -> None: ...
    def answer_start(self, ask_id: str) -> None: ...
    def answer_delta(self, text: str) -> None: ...
    def answer_end(self, reason: str) -> None: ...
    def tick(self, now: float) -> None: ...
    def close(self) -> None: ...


def configure_stdout() -> None:
    """Make stdout UTF-8.

    Whisper routinely emits curly quotes and em dashes. The Windows console defaults to
    cp1252, where printing those raises UnicodeEncodeError and takes the render loop with it.
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except (AttributeError, ValueError):  # pragma: no cover
            pass


class PlainRenderer:
    """Finals only, one per line, flushed immediately. Partials are ignored by design."""

    def final(self, source: int, text: str) -> None:
        print(f"{label(source)}: {text}", flush=True)

    def partial(self, source: int, text: str, committed: str = "") -> None:
        return

    def status(self, text: str) -> None:
        print(f"[{text}]", file=sys.stderr, flush=True)

    def notice(self, text: str) -> None:
        print(f"[{text}]", file=sys.stderr, flush=True)

    def warning(self, text: str) -> None:
        print(f"[warning] {text}", file=sys.stderr, flush=True)

    def error(self, text: str) -> None:
        print(f"[error] {text}", file=sys.stderr, flush=True)

    # Answers go to stderr, like every other non-transcript line. `--plain` exists so stdout
    # is a clean transcript that can be piped; mixing generated text into it would break
    # exactly the contract this renderer is for.
    def answer_start(self, ask_id: str) -> None:
        print("[answer] thinking...", file=sys.stderr, flush=True)

    def answer_delta(self, text: str) -> None:
        print(text, file=sys.stderr, end="", flush=True)

    def answer_end(self, reason: str) -> None:
        suffix = "" if reason == "stop" else f" [{reason}]"
        print(suffix, file=sys.stderr, flush=True)

    def tick(self, now: float) -> None:
        return

    def close(self) -> None:
        return


@dataclass
class _Caption:
    committed: str
    tentative: str
    updated: float


class RichRenderer:
    def __init__(self) -> None:
        from rich.console import Console
        from rich.live import Live

        self._console = Console(highlight=False, soft_wrap=True)
        self._captions: dict[int, _Caption] = {}
        self._status = ""
        self._answering = False
        #: The answer's unfinished last line. Completed lines are printed out of the live
        #: region as soon as they finish; see answer_delta.
        self._answer_tail = ""
        self._live = Live(
            self._renderable(),
            console=self._console,
            # Captions update every ~160ms; refreshing at 8fps would add up to 125ms of
            # display lag on top of that.
            refresh_per_second=20,
            transient=True,
        )
        self._live.start()

    def _renderable(self):
        from rich.text import Text

        body = Text()
        if self._answering:
            body.append("answer: ", style=_ANSWER_STYLE)
            body.append(self._answer_tail or "thinking...", style="green")
        for source, caption in sorted(self._captions.items()):
            if body.plain:
                body.append("\n")
            body.append(f"{label(source)}: ", style=_STYLES.get(source, "bold") + " dim")
            if caption.committed:
                body.append(caption.committed)
            if caption.tentative:
                if caption.committed:
                    body.append(" ")
                body.append(caption.tentative, style="dim italic")
        if self._status:
            if body.plain:
                body.append("\n")
            body.append(self._status, style="dim yellow")
        return body

    def _refresh(self) -> None:
        self._live.update(self._renderable())

    def final(self, source: int, text: str) -> None:
        from rich.text import Text

        self._captions.pop(source, None)
        line = Text()
        line.append(f"{label(source)}: ", style=_STYLES.get(source, "bold"))
        line.append(text)
        # Printing through the Live console scrolls the line above the provisional region.
        self._console.print(line)
        self._refresh()

    def partial(self, source: int, text: str, committed: str = "") -> None:
        # The server guarantees committed is a prefix of text; trust but verify, since a
        # mismatch would duplicate words on screen.
        if committed and text.startswith(committed):
            tentative = text[len(committed) :].strip()
        else:
            committed, tentative = "", text
        self._captions[source] = _Caption(
            committed=committed, tentative=tentative, updated=time.monotonic()
        )
        self._refresh()

    def status(self, text: str) -> None:
        self._status = text
        self._refresh()

    # The three methods below interpolate into a markup string, which is safe only because
    # they carry our own messages. Anything originating outside this process -- answer text,
    # transcripts -- has to go through `Text` instead; see answer_delta.
    def notice(self, text: str) -> None:
        """Like status, but it scrolls into history instead of being replaced.

        The live region holds exactly one status line and truncates it to the terminal
        width, so anything the user has to actually read once -- rather than glance at --
        has to be printed out of the live region instead.
        """
        self._console.print(f"[dim]{text}[/dim]")
        self._refresh()

    def warning(self, text: str) -> None:
        self._console.print(f"[yellow]! {text}[/yellow]")
        self._refresh()

    def error(self, text: str) -> None:
        self._console.print(f"[red]! {text}[/red]")
        self._refresh()

    def answer_start(self, ask_id: str) -> None:
        self._answering = True
        self._answer_tail = ""
        self._console.print(f"[{_ANSWER_STYLE}]-- answer --[/{_ANSWER_STYLE}]")
        self._refresh()

    def answer_delta(self, text: str) -> None:
        """Commit finished lines to scrollback; keep only the unfinished one live.

        ``Live`` truncates its renderable to the console height, so streaming a whole answer
        into the live region would lose the top of it and leave nothing to scroll back to.
        Printing each line as it completes puts the answer in real scrollback and reads
        normally top-to-bottom. Partial lines stay out of ``console.print`` because Live's
        redraw assumes the cursor is at column 0.

        Answer text is wrapped in ``Text`` rather than passed as a string, because
        ``console.print`` parses square brackets as markup: a plain string would drop
        "[p90]" from "latency [p90] was 0.3s" outright, and raise ``MarkupError`` on
        something like "[/]" -- which, from here, would kill the receive loop.
        """
        if not self._answering:
            return
        from rich.text import Text

        self._answer_tail += text
        while "\n" in self._answer_tail:
            line, _, self._answer_tail = self._answer_tail.partition("\n")
            self._console.print(Text(line), style="green")
        self._refresh()

    def answer_end(self, reason: str) -> None:
        if not self._answering:
            return
        from rich.text import Text

        if self._answer_tail:
            self._console.print(Text(self._answer_tail), style="green")
        self._answer_tail = ""
        self._answering = False
        # Say why, when it was not simply finished: a truncated answer and a complete one
        # look identical otherwise.
        if reason != "stop":
            self._console.print(f"[dim yellow][answer: {reason}][/dim yellow]")
        self._refresh()

    def tick(self, now: float) -> None:
        # Only captions expire. An in-flight answer has no TTL -- it ends when the server
        # says it ends.
        stale = [s for s, c in self._captions.items() if now - c.updated > PARTIAL_TTL]
        for source in stale:
            del self._captions[source]
        if stale:
            self._refresh()

    def close(self) -> None:
        self._captions.clear()
        self._status = ""
        self._answering = False
        self._answer_tail = ""
        try:
            self._live.stop()
        except Exception:  # pragma: no cover
            pass


def make_renderer(plain: bool) -> Renderer:
    if plain or not sys.stdout.isatty():
        return PlainRenderer()
    return RichRenderer()
