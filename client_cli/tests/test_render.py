from __future__ import annotations

import io

from meeting_protocol import SOURCE_SPEAKER
from render import (
    _ANSWER_LABEL,
    _END_MARKER,
    _PRIMARY_LABEL,
    _QUICK_LABEL,
    _QUICK_STYLE,
    PlainRenderer,
    RichRenderer,
)


class _Recorder:
    """Stands in for a rich Console, recording what was printed out of the live region."""

    def __init__(self) -> None:
        self.printed: list[str] = []
        #: Style per printed line, so the two answer stages can be told apart.
        self.styles: list[str | None] = []

    def print(self, renderable="", **kwargs) -> None:
        self.printed.append(str(renderable))
        self.styles.append(kwargs.get("style"))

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


# ---------------------------------------------------------------- two stages


def test_rich_labels_each_stage_above_its_first_words():
    renderer, console = rich_renderer()
    renderer.answer_start("a1")
    renderer.answer_delta("the bridge\n", "quick")
    renderer.answer_delta("the answer\n", "primary")
    renderer.answer_end("stop")

    assert console.printed.count(_QUICK_LABEL) == 1
    assert console.printed.count(_PRIMARY_LABEL) == 1
    order = console.printed.index
    assert order(_QUICK_LABEL) < order("the bridge") < order(_PRIMARY_LABEL) < order("the answer")
    renderer.close()


def test_rich_prints_no_label_before_there_is_anything_to_label():
    """The keypress opens the live region ("answer: thinking..."), and that is the feedback.

    Printing a heading into scrollback up front would mean naming a stage before knowing
    which one is about to speak -- and then either lying or relabelling it.
    """
    renderer, console = rich_renderer()
    renderer.answer_start("a1")
    assert console.printed == []
    assert "thinking..." in renderer._renderable().plain
    renderer.close()


def test_rich_commits_an_unfinished_bridge_line_before_the_next_label():
    """Otherwise the answer's first words glue onto a sentence already being spoken.

    The bridge is one paragraph with no trailing newline, so its last line is still sitting
    in the live region when the handoff arrives.
    """
    renderer, console = rich_renderer()
    renderer.answer_start("a1")
    renderer.answer_delta("a bridge with no newline", "quick")
    renderer.answer_delta("the answer proper", "primary")

    assert console.printed.index("a bridge with no newline") < console.printed.index(_PRIMARY_LABEL)
    # And the answer did not inherit the bridge's unfinished line.
    assert renderer._answer_tail == "the answer proper"
    renderer.close()


def test_rich_labels_a_stage_once_however_many_deltas_it_takes():
    renderer, console = rich_renderer()
    renderer.answer_start("a1")
    renderer.answer_delta("one\n", "primary")
    renderer.answer_delta("two\n", "primary")
    renderer.answer_end("stop")
    assert console.printed.count(_ANSWER_LABEL) == 1
    renderer.close()


def test_rich_calls_a_lone_answer_just_the_answer():
    """With the stage off, or a bridge that said nothing, there is nothing to tell apart.

    "primary answer" would be jargon for a distinction that is not on the screen.
    """
    renderer, console = rich_renderer()
    renderer.answer_start("a1")
    renderer.answer_delta("just the answer\n")
    renderer.answer_end("stop")
    assert _ANSWER_LABEL in console.printed
    assert _PRIMARY_LABEL not in console.printed
    assert _QUICK_LABEL not in console.printed
    assert "just the answer" in console.printed
    renderer.close()


def test_rich_dims_the_bridge_and_not_the_answer():
    renderer, console = rich_renderer()
    renderer.answer_start("a1")
    renderer.answer_delta("bridge\n", "quick")
    renderer.answer_delta("answer\n", "primary")

    styles = dict(zip(console.printed, console.styles, strict=False))
    assert styles["bridge"] == _QUICK_STYLE
    assert styles["answer"] == "green"
    assert styles["bridge"] != styles["answer"]
    renderer.close()


def test_rich_dims_the_live_bridge_tail_too():
    renderer, _ = rich_renderer()
    renderer.answer_start("a1")
    renderer.answer_delta("an unfinished bridge", "quick")
    # The live region styles its tail by stage as well, not only the committed lines.
    spans = renderer._renderable().spans
    assert any(span.style == _QUICK_STYLE for span in spans)
    renderer.close()


def test_rich_names_the_stage_in_the_live_region_too():
    """The unfinished line being typed out should not be ambiguous about who is typing it."""
    renderer, _ = rich_renderer()
    renderer.answer_start("a1")
    renderer.answer_delta("an unfinished bridge", "quick")
    assert renderer._renderable().plain.startswith("pre-answer: ")

    renderer.answer_delta("the answer", "primary")
    assert renderer._renderable().plain.startswith("answer: ")
    renderer.close()


def test_rich_resets_the_stage_between_answers():
    """A stale stage would label the next answer's bridge as a handoff from this one."""
    renderer, console = rich_renderer()
    renderer.answer_start("a1")
    renderer.answer_delta("bridge\n", "quick")
    renderer.answer_delta("answer\n", "primary")
    renderer.answer_end("stop")
    assert renderer._answer_stage == ""

    renderer.answer_start("a2")
    before = console.printed.count(_QUICK_LABEL)
    renderer.answer_delta("a fresh bridge\n", "quick")
    # Labelled again, because it is a new answer -- but as a pre-answer, not as a handoff.
    assert console.printed.count(_QUICK_LABEL) == before + 1
    assert console.printed.count(_PRIMARY_LABEL) == 1
    renderer.close()


def test_rich_says_the_bridge_was_the_whole_answer():
    """Silence would leave the candidate waiting mid-sentence for an answer never coming."""
    renderer, console = rich_renderer()
    renderer.answer_start("a1")
    renderer.answer_delta("I'm in Berlin.\n", "quick")
    renderer.answer_end("stop", quick_only=True)

    assert _END_MARKER in console.printed
    assert _PRIMARY_LABEL not in console.printed
    assert not any("answer:" in line for line in console.printed)
    renderer.close()


def test_rich_marks_the_end_after_committing_an_unfinished_bridge_line():
    """Same hazard as the divider: the marker must not glue onto a line being spoken."""
    renderer, console = rich_renderer()
    renderer.answer_start("a1")
    renderer.answer_delta("a bridge with no newline", "quick")
    renderer.answer_end("stop", quick_only=True)

    assert console.printed.index("a bridge with no newline") < console.printed.index(_END_MARKER)
    renderer.close()


def test_rich_does_not_mark_a_two_stage_answer_as_bridge_only():
    renderer, console = rich_renderer()
    renderer.answer_start("a1")
    renderer.answer_delta("bridge\n", "quick")
    renderer.answer_delta("answer\n", "primary")
    renderer.answer_end("stop")
    assert _END_MARKER not in console.printed
    renderer.close()


def test_rich_prefers_a_failure_reason_over_the_end_marker():
    """A bridge that was all there was *because something broke* is not a finished answer."""
    renderer, console = rich_renderer()
    renderer.answer_start("a1")
    renderer.answer_delta("half a brid", "quick")
    renderer.answer_end("stalled", quick_only=True)

    assert _END_MARKER not in console.printed
    assert any("stalled" in line for line in console.printed)
    renderer.close()


def test_plain_says_the_bridge_was_the_whole_answer(capsys):
    renderer = PlainRenderer()
    renderer.answer_start("a1")
    renderer.answer_delta("I'm in Berlin.", "quick")
    renderer.answer_end("stop", quick_only=True)
    assert "[that was the whole answer]" in capsys.readouterr().err


def test_plain_labels_and_separates_the_two_stages(capsys):
    renderer = PlainRenderer()
    renderer.answer_start("a1")
    renderer.answer_delta("the bridge", "quick")
    renderer.answer_delta("the answer", "primary")
    renderer.answer_end("stop")
    # Labelled in this renderer's own register, and a blank line between them so a piped
    # answer is two paragraphs rather than one run-on block.
    assert "[pre-answer]\nthe bridge\n\n[primary answer]\nthe answer" in capsys.readouterr().err


def test_plain_calls_a_lone_answer_just_the_answer(capsys):
    renderer = PlainRenderer()
    renderer.answer_start("a1")
    renderer.answer_delta("just the answer")
    renderer.answer_end("stop")
    err = capsys.readouterr().err
    assert "[answer]\njust the answer" in err
    assert "[primary answer]" not in err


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


def test_rich_does_not_parse_bridge_text_as_markup():
    """The markup hazard exists on the new path too, and the divider must not mask it."""
    renderer, buf = real_console_renderer()
    renderer.answer_start("a1")
    renderer.answer_delta("bridge with [p90] and [/] in it", "quick")
    renderer.answer_delta("answer [bold]text[/bold]\n", "primary")
    renderer.answer_end("stop")

    out = buf.getvalue()
    assert "bridge with [p90] and [/] in it" in out
    assert "answer [bold]text[/bold]" in out
    renderer.close()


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
