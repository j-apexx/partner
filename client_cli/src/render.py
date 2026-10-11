"""Transcript output.

Two renderers. ``plain`` writes one line per final transcript and nothing else, so it can be
piped or redirected. ``rich`` adds a live caption region at the bottom of the terminal, above
which finals scroll:

    They: so the migration is scheduled for next Tuesday     <- final, accurate
    You:  can we push that to                                <- committed, settled
          Thursday                                           <- tentative, still moving

Committed text is shown normally and the tentative tail dimmer, so the part of the caption
that is still liable to be rewritten is visibly distinct from the part that is not.

An answer arrives in one or two stages (see AnswerStage in the protocol): a fast pre-answer to
start speaking from, then -- unless that was already the whole answer, in which case the answer
ends with a marker saying so -- the answer proper underneath a divider. The bridge is rendered
dimmer and is never rewritten: by the time the full answer appears, the candidate has already
said it.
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

#: The pre-answer, dimmer than the answer proper. It is scaffolding: true enough to say while
#: waiting, and abandoned the moment the real answer lands a few lines further down. Dim marks
#: it as the thing to read *first* rather than the thing to read.
_QUICK_STYLE = "green dim"

#: Printed where the bridge ends and the answer begins, so the candidate can see the handoff
#: coming while they are still speaking the line above it.
_STAGE_DIVIDER = "-- full answer --"

#: Printed instead of nothing when the pre-answer turned out to be the whole answer. Silence
#: is not an option there: a candidate who has just read two sentences cannot otherwise tell
#: whether a fuller answer is still coming, and waiting mid-sentence for one that never
#: arrives is the failure this line exists to prevent. Loud rather than dim for the same
#: reason -- a dim line is the one a talking candidate's eye skips.
_END_MARKER = "-- that's the whole answer --"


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
    #: ``stage`` defaults, so a renderer that does not distinguish the two needs no change
    #: and neither does a call site with nothing to pass. Same for ``quick_only``, which says
    #: the pre-answer was the whole answer and nothing more is coming.
    def answer_delta(self, text: str, stage: str = "primary") -> None: ...
    def answer_end(self, reason: str, quick_only: bool = False) -> None: ...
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

    def __init__(self) -> None:
        #: The answer stage currently being written, "" between answers.
        self._stage = ""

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
        self._stage = ""
        print("[answer] thinking...", file=sys.stderr, flush=True)

    def answer_delta(self, text: str, stage: str = "primary") -> None:
        if self._stage and stage != self._stage:
            # A blank line at the handoff, so a piped answer is two paragraphs rather than
            # one run-on one. Two newlines, because deltas are printed with `end=""` and the
            # bridge's last line is still open. No label: stderr is for a human reading along.
            print("\n\n", file=sys.stderr, end="", flush=True)
        self._stage = stage
        print(text, file=sys.stderr, end="", flush=True)

    def answer_end(self, reason: str, quick_only: bool = False) -> None:
        self._stage = ""
        if reason != "stop":
            suffix = f" [{reason}]"
        elif quick_only:
            # The same need as the rich marker, in the one register this renderer has.
            suffix = " [that was the whole answer]"
        else:
            suffix = ""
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
        #: Which stage `_answer_tail` belongs to, "" before any text has arrived.
        self._answer_stage = ""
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
            body.append(self._answer_tail or "thinking...", style=self._stage_style())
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

    def _stage_style(self) -> str:
        return _QUICK_STYLE if self._answer_stage == "quick" else "green"

    def answer_start(self, ask_id: str) -> None:
        self._answering = True
        self._answer_tail = ""
        # Reset, or a two-stage answer would print a stale divider into the next one.
        self._answer_stage = ""
        self._console.print(f"[{_ANSWER_STYLE}]-- answer --[/{_ANSWER_STYLE}]")
        self._refresh()

    def answer_delta(self, text: str, stage: str = "primary") -> None:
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

        On the handoff from the pre-answer to the answer proper, the bridge's unfinished last
        line is committed *before* the divider is printed. Otherwise the answer's first words
        would glue themselves onto the end of a sentence the candidate has already spoken.
        """
        if not self._answering:
            return
        from rich.text import Text

        if self._answer_stage and stage != self._answer_stage:
            if self._answer_tail:
                self._console.print(Text(self._answer_tail), style=self._stage_style())
                self._answer_tail = ""
            # Through `Text` and a style argument, like the answer lines around it, rather
            # than as a markup string: it sits in the middle of text that must never be
            # parsed, and one path for all of it is one path to get wrong.
            self._console.print(Text(_STAGE_DIVIDER), style=_ANSWER_STYLE)
        self._answer_stage = stage

        self._answer_tail += text
        while "\n" in self._answer_tail:
            line, _, self._answer_tail = self._answer_tail.partition("\n")
            self._console.print(Text(line), style=self._stage_style())
        self._refresh()

    def answer_end(self, reason: str, quick_only: bool = False) -> None:
        if not self._answering:
            return
        from rich.text import Text

        if self._answer_tail:
            self._console.print(Text(self._answer_tail), style=self._stage_style())
        self._answer_tail = ""
        self._answering = False
        self._answer_stage = ""
        # Say why, when it was not simply finished: a truncated answer and a complete one
        # look identical otherwise.
        if reason != "stop":
            self._console.print(f"[dim yellow][answer: {reason}][/dim yellow]")
        elif quick_only:
            # The server dropped the answer proper because the pre-answer already *was* the
            # answer. Printed after the tail is committed, and through `Text` with a style
            # argument like the divider, for the same reason: it must not glue itself onto a
            # sentence the candidate is still speaking.
            self._console.print(Text(_END_MARKER), style=_ANSWER_STYLE)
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
        self._answer_stage = ""
        try:
            self._live.stop()
        except Exception:  # pragma: no cover
            pass


def make_renderer(plain: bool) -> Renderer:
    if plain or not sys.stdout.isatty():
        return PlainRenderer()
    return RichRenderer()
