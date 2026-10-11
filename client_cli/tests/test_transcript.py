from __future__ import annotations

from meeting_protocol import SOURCE_MIC, SOURCE_SPEAKER
from transcript import OMISSION_MARKER, TranscriptBuffer


def buffer(**kwargs) -> TranscriptBuffer:
    kwargs.setdefault("max_chars", 10_000)
    kwargs.setdefault("max_turns", 100)
    kwargs.setdefault("partial_ttl_s", 8.0)
    return TranscriptBuffer(**kwargs)


def test_an_empty_buffer_renders_nothing():
    buf = buffer()
    assert buf.empty
    assert buf.render() == ""


def test_finals_are_labelled_and_kept_in_arrival_order():
    buf = buffer()
    buf.add_final(SOURCE_SPEAKER, "tell me about VPCs")
    buf.add_final(SOURCE_MIC, "sure, happy to")
    assert buf.render() == "They: tell me about VPCs\nYou: sure, happy to"
    assert not buf.empty


def test_consecutive_turns_from_one_speaker_merge():
    buf = buffer()
    buf.add_final(SOURCE_SPEAKER, "so about the migration.")
    buf.add_final(SOURCE_SPEAKER, "how would you phase it?")
    buf.add_final(SOURCE_MIC, "in three stages")
    assert buf.render() == (
        "They: so about the migration. how would you phase it?\nYou: in three stages"
    )


def test_blank_and_whitespace_text_is_ignored():
    buf = buffer()
    buf.add_final(SOURCE_MIC, "   ")
    buf.add_final(SOURCE_MIC, "")
    assert buf.empty


def test_a_live_partial_is_rendered_as_still_speaking():
    """The whole point: at ask time the question usually exists only as a caption."""
    buf = buffer()
    buf.note_partial(SOURCE_SPEAKER, "and how does that handle transit")
    assert not buf.empty
    assert buf.render() == "They (still speaking): and how does that handle transit"


def test_the_partial_comes_last_after_the_finals():
    buf = buffer()
    buf.add_final(SOURCE_SPEAKER, "first question")
    buf.note_partial(SOURCE_MIC, "well I think")
    assert buf.render().splitlines() == [
        "They: first question",
        "You (still speaking): well I think",
    ]


def test_a_final_replaces_the_partial_it_was_transcribed_from():
    """Otherwise the same sentence reaches the model twice, once as fact, once as guess."""
    buf = buffer()
    buf.note_partial(SOURCE_SPEAKER, "tell me about VP")
    buf.add_final(SOURCE_SPEAKER, "tell me about VPCs")
    assert buf.render() == "They: tell me about VPCs"


def test_a_final_does_not_disturb_the_other_source_partial():
    buf = buffer()
    buf.note_partial(SOURCE_MIC, "I was saying")
    buf.add_final(SOURCE_SPEAKER, "go on")
    assert buf.render().splitlines() == ["They: go on", "You (still speaking): I was saying"]


def test_an_empty_partial_clears_the_live_line():
    buf = buffer()
    buf.note_partial(SOURCE_SPEAKER, "something")
    buf.note_partial(SOURCE_SPEAKER, "")
    assert buf.empty


def test_a_stale_partial_is_not_rendered_as_still_speaking():
    buf = buffer(partial_ttl_s=5.0)
    buf.note_partial(SOURCE_SPEAKER, "ancient caption")
    # `render` takes `now` so staleness is testable without sleeping.
    assert buf.render(now=_monotonic_plus(buf, 6.0)) == ""


def test_the_turn_cap_drops_the_oldest_and_says_so():
    buf = buffer(max_turns=2)
    buf.add_final(SOURCE_SPEAKER, "one")
    buf.add_final(SOURCE_MIC, "two")
    buf.add_final(SOURCE_SPEAKER, "three")
    assert buf.render().splitlines() == [OMISSION_MARKER, "You: two", "They: three"]


def test_the_character_cap_drops_whole_turns():
    buf = buffer(max_chars=20)
    buf.add_final(SOURCE_SPEAKER, "a" * 15)
    buf.add_final(SOURCE_MIC, "b" * 15)
    rendered = buf.render()
    assert rendered.startswith(OMISSION_MARKER)
    assert "a" * 15 not in rendered
    assert "b" * 15 in rendered


def test_no_omission_marker_when_nothing_was_dropped():
    buf = buffer()
    buf.add_final(SOURCE_MIC, "short")
    assert OMISSION_MARKER not in buf.render()


def test_renders_the_same_text_as_the_server():
    """The parity contract. The server owns the transcript now, and the text a model sees must
    not have changed when ownership moved -- both output contracts were tuned against this
    shape, and the server's `recent_transcript` trims it line by line assuming one line is one
    merged turn.

    The same literal is asserted from the other side in
    `server/tests/test_transcript_render.py` -- `test_matches_the_clients_renderer`. Two pinned
    copies rather than one shared constant because the two projects never import each other
    (only `protocol` does), which is the same reason OMISSION_MARKER is duplicated.
    """
    buf = buffer()
    buf.add_final(SOURCE_SPEAKER, "So tell me about a system you designed.")
    buf.add_final(SOURCE_MIC, "Sure.")
    buf.add_final(SOURCE_MIC, "I built the ingest pipeline at my last job.")
    buf.add_final(SOURCE_SPEAKER, "What did it run on?")
    buf.note_partial(SOURCE_SPEAKER, "And how did you test")

    assert buf.render() == (
        "They: So tell me about a system you designed.\n"
        "You: Sure. I built the ingest pipeline at my last job.\n"
        "They: What did it run on?\n"
        "They (still speaking): And how did you test"
    )


def _monotonic_plus(buf: TranscriptBuffer, offset: float) -> float:
    """The arrival time the buffer stamped, plus an offset."""
    partial = next(iter(buf._partials.values()))
    return partial.at + offset
