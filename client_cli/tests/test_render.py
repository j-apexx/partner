from __future__ import annotations

import io

from meeting_protocol import SOURCE_SPEAKER
from render import PlainRenderer, RichRenderer


class _Recorder:
    """Stands in for a rich Console, recording what was printed out of the live region."""

    def __init__(self) -> None:
        self.printed: list[str] = []

    def print(self, renderable="", **kwargs) -> None:
        self.printed.append(str(renderable))

    # Stands in for the Live handle as well, where only these two are ever called.
    def update(self, *_args, **_kwargs) -> None:
        return None

    def stop(self) -> None:
        return None


def rich_renderer() -> tuple[RichRenderer, _Recorder]:
    """A RichRenderer with its console and live region replaced by a recorder."""
    renderer = RichRenderer()
    renderer._live.stop()  # release the real live region before swapping it out
    recorder = _Recorder()
    renderer._console = recorder
    renderer._live = _Recorder()
    return renderer, recorder


# ---------------------------------------------------------------- plain


def test_plain_keeps_answers_out_of_stdout(capsys):
    """`--plain` exists so stdout is a pipeable transcript; generated text must not pollute it."""
    renderer = PlainRenderer()
    renderer.final(SOURCE_SPEAKER, "a real transcript line")
    renderer.answer_start("a1")
    renderer.answer_delta("say this")
    renderer.answer_end("stop")

    captured = capsys.readouterr()
    assert captured.out == "They: a real transcript line\n"
    assert "say this" in captured.err


def test_plain_flags_an_answer_that_did_not_finish(capsys):
    renderer = PlainRenderer()
    renderer.answer_start("a1")
    renderer.answer_delta("half an ans")
    renderer.answer_end("stalled")
    assert "[stalled]" in capsys.readouterr().err


# ---------------------------------------------------------------- rich


def test_rich_notice_scrolls_but_status_does_not():
    """A status is replaced and clipped to the terminal width; a notice has to survive."""
    renderer, console = rich_renderer()
    renderer.status("connected: a very long line that the live region would clip")
    renderer.notice("press '?' to ask what you should say")

    assert len(console.printed) == 1
    assert "press '?' to ask what you should say" in console.printed[0]
    assert "connected:" in renderer._renderable().plain
    renderer.close()


def test_rich_commits_finished_lines_and_keeps_the_last_one_live():
    """Live truncates to the console height, so only the unfinished line may stay in it."""
    renderer, console = rich_renderer()
    renderer.answer_start("a1")
    renderer.answer_delta("first line\nsecond line\nthird")

    assert "first line" in console.printed
    assert "second line" in console.printed
    assert "third" not in console.printed
    assert renderer._answer_tail == "third"
    renderer.close()


def test_rich_flushes_the_trailing_line_on_end():
    renderer, console = rich_renderer()
    renderer.answer_start("a1")
    renderer.answer_delta("one line\nand a tail")
    renderer.answer_end("stop")

    assert "and a tail" in console.printed
    assert renderer._answer_tail == ""
    assert renderer._answering is False
    renderer.close()


def test_rich_shows_why_an_answer_stopped_early():
    renderer, console = rich_renderer()
    renderer.answer_start("a1")
    renderer.answer_end("superseded")
    assert any("superseded" in line for line in console.printed)
    renderer.close()


def test_rich_says_nothing_extra_when_an_answer_simply_finished():
    renderer, console = rich_renderer()
    renderer.answer_start("a1")
    renderer.answer_delta("done\n")
    renderer.answer_end("stop")
    assert not any("answer:" in line for line in console.printed)
    renderer.close()


def test_rich_ignores_deltas_outside_an_answer():
    """A delta from a superseded ask can still arrive after its end."""
    renderer, console = rich_renderer()
    renderer.answer_delta("stray text\n")
    renderer.answer_end("stop")
    assert console.printed == []
    renderer.close()


def test_rich_shows_the_in_flight_answer_above_the_captions():
    renderer, _ = rich_renderer()
    renderer.answer_start("a1")
    renderer.answer_delta("start reading this")
    renderer.partial(SOURCE_SPEAKER, "still talking")

    rendered = renderer._renderable().plain
    assert rendered.index("start reading this") < rendered.index("still talking")
    renderer.close()


def real_console_renderer() -> tuple[RichRenderer, io.StringIO]:
    """A RichRenderer driving a real Console into a buffer.

    The _Recorder above cannot be used for markup tests: it stringifies whatever it is
    handed, so `str(Text(s)) == s` and a raw-string regression would pass unnoticed. Only a
    real Console actually runs the markup parser.
    """
    from rich.console import Console

    renderer = RichRenderer()
    renderer._live.stop()
    buf = io.StringIO()
    renderer._console = Console(highlight=False, soft_wrap=True, file=buf, width=200)
    renderer._live = _Recorder()
    return renderer, buf


def test_rich_does_not_parse_answer_text_as_markup():
    """`console.print` reads square brackets as style tags, and answers are not ours.

    Before this was fixed, "[p90]" vanished from the line entirely -- an answer quietly
    missing the very number it hinged on.
    """
    renderer, buf = real_console_renderer()
    renderer.answer_start("a1")
    renderer.answer_delta("latency [p90] was 0.3s\n")
    renderer.answer_end("stop")

    assert "latency [p90] was 0.3s" in buf.getvalue()
    renderer.close()


def test_rich_survives_answer_text_that_looks_like_a_closing_tag():
    """ "[/]" raised MarkupError, which from `_handle` would take down the receive loop."""
    renderer, buf = real_console_renderer()
    renderer.answer_start("a1")
    renderer.answer_delta("see [/] here\nand [bold]this[/bold] too\n")
    renderer.answer_end("stop")

    out = buf.getvalue()
    assert "see [/] here" in out
    # Markup that would otherwise have been *applied* stays literal instead.
    assert "[bold]this[/bold]" in out
    renderer.close()


def test_rich_keeps_brackets_in_the_unfinished_trailing_line():
    """answer_end flushes the tail through a separate print; it needs the same treatment."""
    renderer, buf = real_console_renderer()
    renderer.answer_start("a1")
    renderer.answer_delta("tail with [p99] and no newline")
    renderer.answer_end("stop")

    assert "tail with [p99] and no newline" in buf.getvalue()
    renderer.close()


def test_plain_passes_answer_text_through_untouched(capsys):
    renderer = PlainRenderer()
    renderer.answer_start("a1")
    renderer.answer_delta("latency [p90] was 0.3s and [/] too")
    renderer.answer_end("stop")
    assert "latency [p90] was 0.3s and [/] too" in capsys.readouterr().err


def test_rich_tick_does_not_evict_an_answer():
    """Captions expire; an answer ends only when the server says so."""
    renderer, _ = rich_renderer()
    renderer.answer_start("a1")
    renderer.answer_delta("still here")
    renderer.tick(now=1e9)
    assert renderer._answering is True
    assert "still here" in renderer._renderable().plain
    renderer.close()
