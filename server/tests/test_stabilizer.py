"""LocalAgreement-2 tests: no model, no audio, no asyncio."""

from __future__ import annotations

from stabilizer import LocalAgreement


def test_first_hypothesis_commits_nothing():
    # Nothing to agree with yet, so it is all provisional.
    out = LocalAgreement().update("and so my")
    assert out.committed == ""
    assert out.tentative == "and so my"
    assert out.text == "and so my"


def test_two_agreeing_hypotheses_commit_the_shared_prefix():
    agree = LocalAgreement()
    agree.update("and so my")
    out = agree.update("and so my fellow americans")
    assert out.committed == "and so my"
    assert out.tentative == "fellow americans"


def test_committed_text_survives_a_contradicting_hypothesis():
    """The whole point: settled words must not be rewritten on screen."""
    agree = LocalAgreement()
    agree.update("what your country")
    assert agree.update("what your country can do").committed == "what your country"
    out = agree.update("what your cat can do")
    assert out.committed == "what your country"


def test_disagreement_stops_the_commit_at_the_divergence():
    agree = LocalAgreement()
    agree.update("like your cut")
    out = agree.update("like your country can do")
    assert out.committed == "like your"
    assert out.tentative == "country can do"


def test_punctuation_and_case_do_not_block_commitment():
    # whisper returns "And so my" one moment and "And so, my" the next; a comma must not
    # prevent a word from settling.
    agree = LocalAgreement()
    agree.update("And so my fellow")
    out = agree.update("And so, my fellow Americans")
    assert out.committed == "And so, my fellow"
    assert out.tentative == "Americans"


def test_committed_text_is_always_a_prefix_of_text():
    """The client slices text by len(committed), so this invariant is load-bearing."""
    agree = LocalAgreement()
    for hypothesis in [
        "what",
        "what your",
        "what your country",
        "what your cat",
        "what your country can do for you",
        "what your country can do for you ask",
    ]:
        out = agree.update(hypothesis)
        assert out.text.startswith(out.committed)


def test_commitment_never_shrinks():
    agree = LocalAgreement()
    lengths = []
    for hypothesis in [
        "the migration is",
        "the migration is scheduled",
        "the migration is scheduled for",
        "the mitigation is scheduled for next",
        "the migration is scheduled for next tuesday",
    ]:
        lengths.append(len(agree.update(hypothesis).committed))
    assert lengths == sorted(lengths)


def test_a_shorter_hypothesis_yields_no_tentative_tail():
    agree = LocalAgreement()
    agree.update("one two three")
    agree.update("one two three")
    out = agree.update("one two")
    assert out.committed == "one two three"
    assert out.tentative == ""


def test_reset_clears_everything_for_the_next_utterance():
    agree = LocalAgreement()
    agree.update("first utterance")
    agree.update("first utterance text")
    assert agree.committed
    agree.reset()
    out = agree.update("second utterance")
    assert out.committed == ""
    assert out.tentative == "second utterance"


def test_empty_hypothesis_is_harmless():
    agree = LocalAgreement()
    assert agree.update("").text == ""
    assert agree.update("").committed == ""


def test_repeated_identical_hypotheses_commit_everything():
    agree = LocalAgreement()
    agree.update("sounds good to me")
    out = agree.update("sounds good to me")
    assert out.committed == "sounds good to me"
    assert out.tentative == ""
