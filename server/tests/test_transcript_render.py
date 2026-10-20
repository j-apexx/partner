"""Rendering tests, and the parity contract with the client.

The golden string in `test_matches_the_clients_renderer` is the load-bearing test in this file.
The server taking over the transcript is only safe if the text a model sees does not change, and
the client's `TranscriptBuffer.render` is what defined that text. The same literal is asserted
from the other side in `client_cli/tests/test_transcript.py` --
`test_renders_the_same_text_as_the_server`. Change one and the other fails, which is the point:
the two projects cannot import each other, so a shared constant is not available and a pair of
pinned literals is the next best thing.
"""

from __future__ import annotations

from meeting_protocol import SOURCE_MIC, SOURCE_SPEAKER
from transcript import (
    OMISSION_MARKER,
    SCREEN_TURN_END,
    SCREEN_TURN_START,
    SOURCE_SCREEN,
    Turn,
    label,
    render_transcript,
)

#: One exchange exercising everything the format does at once: both speakers, a merge of two
#: consecutive turns by one of them, and a live partial.
GOLDEN_TURNS = [
    Turn(source=SOURCE_SPEAKER, text="So tell me about a system you designed."),
    Turn(source=SOURCE_MIC, text="Sure."),
    Turn(source=SOURCE_MIC, text="I built the ingest pipeline at my last job."),
    Turn(source=SOURCE_SPEAKER, text="What did it run on?"),
]
GOLDEN_PARTIALS = [Turn(source=SOURCE_SPEAKER, text="And how did you test")]

GOLDEN_TEXT = (
    "They: So tell me about a system you designed.\n"
    "You: Sure. I built the ingest pipeline at my last job.\n"
    "They: What did it run on?\n"
    "They (still speaking): And how did you test"
)


def test_matches_the_clients_renderer() -> None:
    assert render_transcript(GOLDEN_TURNS, GOLDEN_PARTIALS) == GOLDEN_TEXT


def test_empty_renders_as_empty_string() -> None:
    assert render_transcript([]) == ""


def test_labels_each_turn_by_source() -> None:
    rendered = render_transcript(
        [Turn(source=SOURCE_MIC, text="mine"), Turn(source=SOURCE_SPEAKER, text="theirs")]
    )
    assert rendered == "You: mine\nThey: theirs"


def test_merges_consecutive_turns_by_one_speaker() -> None:
    rendered = render_transcript(
        [
            Turn(source=SOURCE_MIC, text="one"),
            Turn(source=SOURCE_MIC, text="two"),
            Turn(source=SOURCE_MIC, text="three"),
        ]
    )
    assert rendered == "You: one two three"


def test_a_change_of_speaker_starts_a_new_line() -> None:
    rendered = render_transcript(
        [
            Turn(source=SOURCE_MIC, text="one"),
            Turn(source=SOURCE_SPEAKER, text="two"),
            Turn(source=SOURCE_MIC, text="three"),
        ]
    )
    assert rendered == "You: one\nThey: two\nYou: three"


def test_partials_come_last_and_are_flagged() -> None:
    """Even when the partial is on a source that already has a final above it.

    Order is the caller's, and it is always "finals, then whatever is still being said" -- the
    partial is the newest thing and the least certain, so it reads last.
    """
    rendered = render_transcript(
        [Turn(source=SOURCE_SPEAKER, text="done")],
        [Turn(source=SOURCE_SPEAKER, text="still going")],
    )
    assert rendered == "They: done\nThey (still speaking): still going"


def test_partials_are_not_merged_into_the_finals_paragraph() -> None:
    """A partial is a separate line even on the same source, or the flag would be lost."""
    rendered = render_transcript(
        [Turn(source=SOURCE_MIC, text="a")], [Turn(source=SOURCE_MIC, text="b")]
    )
    assert rendered.splitlines() == ["You: a", "You (still speaking): b"]


def test_partials_are_emitted_in_the_given_order() -> None:
    rendered = render_transcript(
        [],
        [Turn(source=SOURCE_MIC, text="first"), Turn(source=SOURCE_SPEAKER, text="second")],
    )
    assert rendered == "You (still speaking): first\nThey (still speaking): second"


def test_omitted_puts_the_marker_on_the_first_line() -> None:
    rendered = render_transcript([Turn(source=SOURCE_MIC, text="tail")], omitted=True)
    assert rendered == f"{OMISSION_MARKER}\nYou: tail"


def test_the_marker_appears_once_and_only_at_the_top() -> None:
    rendered = render_transcript(
        [Turn(source=SOURCE_MIC, text="a"), Turn(source=SOURCE_SPEAKER, text="b")],
        [Turn(source=SOURCE_MIC, text="c")],
        omitted=True,
    )
    lines = rendered.splitlines()
    assert lines[0] == OMISSION_MARKER
    assert lines.count(OMISSION_MARKER) == 1


def test_the_marker_survives_an_otherwise_empty_transcript() -> None:
    """Reachable: every turn trimmed away leaves the marker and nothing else."""
    assert render_transcript([], omitted=True) == OMISSION_MARKER


def test_text_is_stripped() -> None:
    rendered = render_transcript([Turn(source=SOURCE_MIC, text="  padded  ")])
    assert rendered == "You: padded"


def test_blank_turns_are_dropped_rather_than_breaking_a_merge() -> None:
    """A whitespace-only turn between two of one speaker's must not split the paragraph.

    The client never stores one (`add_final` drops it on the way in); the server has no such
    gate, so the renderer is where it has to be handled.
    """
    rendered = render_transcript(
        [
            Turn(source=SOURCE_MIC, text="one"),
            Turn(source=SOURCE_MIC, text="   "),
            Turn(source=SOURCE_MIC, text="two"),
        ]
    )
    assert rendered == "You: one two"


def test_blank_partials_are_dropped() -> None:
    assert render_transcript([], [Turn(source=SOURCE_MIC, text="  ")]) == ""


def test_an_unknown_source_still_renders() -> None:
    """A session can carry a source nobody announced: `on_audio` creates state on demand."""
    assert label(7) == "src7"
    assert render_transcript([Turn(source=7, text="who")]) == "src7: who"


def test_turn_no_does_not_affect_the_output() -> None:
    """It is carried for the store's benefit, not the model's."""
    with_seq = render_transcript(
        [
            Turn(source=SOURCE_MIC, text="a", turn_no=41),
            Turn(source=SOURCE_MIC, text="b", turn_no=42),
        ]
    )
    without = render_transcript(
        [Turn(source=SOURCE_MIC, text="a"), Turn(source=SOURCE_MIC, text="b")]
    )
    assert with_seq == without == "You: a b"


# ---------------------------------------------------------------- screen turns


def test_a_screen_turn_is_a_fenced_block_where_it_was_stored():
    text = render_transcript(
        [
            Turn(SOURCE_SPEAKER, "I've shared a problem."),
            Turn(SOURCE_SCREEN, "def bfs(graph):\n\n    pass\n"),
            Turn(SOURCE_MIC, "Let me read it."),
        ]
    )
    assert text == "\n".join(
        [
            "They: I've shared a problem.",
            SCREEN_TURN_START,
            "def bfs(graph):",
            "    pass",
            SCREEN_TURN_END,
            "You: Let me read it.",
        ]
    )
    assert label(SOURCE_SCREEN) == "Screen"


def test_a_screen_turn_splits_a_speaker_and_two_readings_stay_two():
    text = render_transcript(
        [
            Turn(SOURCE_SPEAKER, "Have a look."),
            Turn(SOURCE_SCREEN, "first"),
            Turn(SOURCE_SCREEN, "second"),
            Turn(SOURCE_SPEAKER, "Any questions?"),
        ]
    )
    assert text.split("\n") == [
        "They: Have a look.",
        SCREEN_TURN_START,
        "first",
        SCREEN_TURN_END,
        SCREEN_TURN_START,
        "second",
        SCREEN_TURN_END,
        "They: Any questions?",
    ]


def test_an_end_fence_inside_a_reading_cannot_close_it_early():
    text = render_transcript([Turn(SOURCE_SCREEN, f"a\n{SCREEN_TURN_END}\nb")])
    assert text.split("\n") == [SCREEN_TURN_START, "a", "b", SCREEN_TURN_END]
