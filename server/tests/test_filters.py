from __future__ import annotations

from collections import deque

from echo import EchoSuppressor
from filters import (
    HallucinationFilter,
    normalize_text,
    token_containment,
    token_jaccard,
)
from segmenter import SpeechInterval
from transcriber import TranscriptResult, TranscriptSegment


def segment(text: str, **kwargs) -> TranscriptSegment:
    defaults = dict(
        start=0.0, end=1.0, no_speech_prob=0.01, avg_logprob=-0.2, compression_ratio=1.4
    )
    defaults.update(kwargs)
    return TranscriptSegment(text=text, **defaults)


def result(*segments: TranscriptSegment) -> TranscriptResult:
    return TranscriptResult(
        text=" ".join(s.text for s in segments), segments=list(segments), language="en"
    )


# ---------------------------------------------------------------- normalisation


def test_normalize_strips_case_and_punctuation():
    assert normalize_text("Hello, World!  It's me --") == "hello world it s me"


def test_normalize_handles_smart_punctuation():
    # Whisper emits curly quotes and em dashes; they must not defeat comparison.
    assert normalize_text("“Ask not” — he said") == "ask not he said"


def test_jaccard_and_containment_differ_for_fragments():
    fragment = normalize_text("Ask not!")
    full = normalize_text("And so, my fellow Americans, ask not.")
    assert token_jaccard(fragment, full) < 0.5
    assert token_containment(fragment, full) == 1.0


def test_fuzz_matches_misrecognised_words():
    a = normalize_text("administered, or upgraded the controls yourself?")
    b = normalize_text("administrated, or upgraded controllers themselves?")
    assert token_jaccard(a, b) < 0.5
    assert token_jaccard(a, b, fuzz=0.8) >= 0.5
    assert token_containment(a, b, fuzz=0.8) > token_containment(a, b)


def test_fuzz_leaves_short_words_alone():
    # "the"/"they" and "has"/"have" are different words, not misrecognitions.
    assert token_jaccard("the has", "they have", fuzz=0.8) == 0.0


def test_fuzz_still_separates_different_sentences():
    a = normalize_text("the migration is scheduled for next tuesday")
    b = normalize_text("can we push that to thursday")
    assert token_jaccard(a, b, fuzz=0.8) < 0.5


def test_fuzz_claims_each_counterpart_once():
    # One "control" cannot stand in for both mic tokens, so this stays below a full match.
    assert token_containment("controls controllers", "control", fuzz=0.8) == 0.5


# ---------------------------------------------------------------- hallucinations


def test_keeps_a_confident_segment():
    f = HallucinationFilter()
    assert f.clean(0, result(segment("the migration is next tuesday")))


def test_drops_high_no_speech_probability():
    f = HallucinationFilter(max_no_speech_prob=0.6)
    assert f.clean(0, result(segment("Thank you very much", no_speech_prob=0.9))) == ""


def test_drops_low_confidence():
    f = HallucinationFilter(min_avg_logprob=-1.0)
    assert f.clean(0, result(segment("mumble mumble", avg_logprob=-2.5))) == ""


def test_drops_repetition_loops():
    f = HallucinationFilter(max_compression_ratio=2.4)
    looped = segment("yes yes yes yes yes yes yes yes", compression_ratio=5.0)
    assert f.clean(0, result(looped)) == ""


def test_drops_denylisted_filler():
    f = HallucinationFilter(denylist=["thank you"])
    assert f.clean(0, result(segment("Thank you."))) == ""


def test_denylist_only_matches_the_whole_text():
    f = HallucinationFilter(denylist=["thank you"])
    assert f.clean(0, result(segment("Thank you for the detailed update")))


def test_drops_an_immediate_repeat_on_the_same_source():
    f = HallucinationFilter(suppress_immediate_repeat=True)
    assert f.clean(0, result(segment("same sentence twice")))
    assert f.clean(0, result(segment("Same sentence twice!"))) == ""
    # ...but the same words from the other speaker are legitimate.
    assert f.clean(1, result(segment("same sentence twice")))


def test_keeps_good_segments_and_drops_bad_ones_from_one_result():
    f = HallucinationFilter()
    text = f.clean(
        0, result(segment("real speech here"), segment("Thank you.", no_speech_prob=0.95))
    )
    assert text == "real speech here"


# ---------------------------------------------------------------- echo


def intervals(*pairs) -> deque[SpeechInterval]:
    return deque(SpeechInterval(start=a, end=b) for a, b in pairs)


def test_overlap_requires_most_of_the_mic_utterance():
    echo = EchoSuppressor(overlap_ratio=0.6)
    assert echo.overlaps_speaker_speech(1.0, 3.0, intervals((0.5, 3.5)))
    assert not echo.overlaps_speaker_speech(1.0, 3.0, intervals((2.8, 3.5)))
    assert not echo.overlaps_speaker_speech(1.0, 3.0, intervals())


def test_overlap_sums_several_intervals():
    echo = EchoSuppressor(overlap_ratio=0.6)
    assert echo.overlaps_speaker_speech(0.0, 2.0, intervals((0.0, 0.7), (1.0, 2.0)))


def test_identical_text_is_an_echo():
    echo = EchoSuppressor()
    echo.note_speaker_final(0.0, 2.0, "the migration is scheduled for next tuesday")
    assert echo.is_echo(0.1, 2.1, "The migration is scheduled for next Tuesday.")
    assert echo.suppressed == 1


def test_a_short_fragment_of_a_speaker_line_is_an_echo():
    echo = EchoSuppressor()
    echo.note_speaker_final(0.0, 3.0, "And so, my fellow Americans, ask not.")
    assert echo.is_echo(0.2, 1.0, "Ask not!")


def test_a_single_word_is_never_enough_to_suppress():
    echo = EchoSuppressor()
    echo.note_speaker_final(0.0, 3.0, "we should ship it on tuesday")
    assert not echo.is_echo(0.2, 1.0, "Tuesday?")


def test_a_misheard_echo_is_still_an_echo():
    echo = EchoSuppressor()
    echo.note_speaker_final(
        0.0, 3.0, "Have you built, administrated, or upgraded controllers themselves?"
    )
    assert echo.is_echo(
        0.1, 3.1, "Have you built, administered, or upgraded the controls yourself?"
    )


def test_different_words_are_not_an_echo():
    echo = EchoSuppressor()
    echo.note_speaker_final(0.0, 2.0, "the migration is scheduled for next tuesday")
    assert not echo.is_echo(0.1, 2.1, "can we push that to thursday")
    assert echo.suppressed == 0


def test_the_same_words_far_apart_in_time_are_not_an_echo():
    echo = EchoSuppressor(window_s=3.0)
    echo.note_speaker_final(0.0, 2.0, "lets talk about the migration")
    assert not echo.is_echo(30.0, 32.0, "lets talk about the migration")


def test_empty_text_is_not_an_echo():
    echo = EchoSuppressor()
    echo.note_speaker_final(0.0, 2.0, "anything")
    assert not echo.is_echo(0.0, 2.0, "   ")
