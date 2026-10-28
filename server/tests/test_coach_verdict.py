"""The pre-answer's verdict, decided by rule from the kind of question, and what the grader and
the judge are told about it."""

from __future__ import annotations

from coach import prompts
from coach.transcript import parse
from coach.verdict import NEEDS_MORE, explain, verdict_by_rule

TRANSCRIPT = """\
They: Can you tell us a little about yourself and your background?
You: Sure. I started as a backup administrator and moved into cloud engineering.
They: Thanks. Are you a contractor or an employee?
You: A contractor.
"""


def test_a_complete_on_a_question_the_rules_reserve_for_more_is_wrong():
    for kind in NEEDS_MORE:
        assert verdict_by_rule(kind, True) is False
        assert verdict_by_rule(kind, False) is True


def test_a_single_fact_and_small_talk_are_left_to_judgement():
    for kind in ("logistics", "other", None, "something new"):
        assert verdict_by_rule(kind, True) is None
        assert verdict_by_rule(kind, False) is None
    assert verdict_by_rule("experience", None) is None


def test_the_explanation_says_what_the_rules_decide():
    assert "whole answer to the question, not as an opening" in explain("experience", True)
    assert "MORE is right here" in explain("technical", False)
    assert "yours to judge" in explain("logistics", True)
    assert "gave no verdict" in explain("experience", None)


def _unwrapped(text: str) -> str:
    """The prompt's prose with its line wrapping undone, to match a phrase across a break."""
    return " ".join(text.split())


def _exchange(kind: str) -> dict:
    return {
        "idx": 0,
        "kind": kind,
        "question_turns": [0],
        "answer_turns": [1],
        "reaction_turn": 2,
        "question": "Tell us about yourself",
    }


def test_the_grader_is_told_the_rules_decision_and_the_kind():
    transcript = parse(TRANSCRIPT)
    replay = {"quick": "I am a cloud engineer.", "verdict": True, "quick_only": True}
    system, user = prompts.session_grade(transcript, "", _exchange("experience"), replay, None)
    assert '<question kind="experience">' in user
    assert "<verdict_check>" in user
    assert "By the pre-answer's own rules a COMPLETE here is wrong" in user
    assert "(none -- the pre-answer ended the answer)" in user
    # The rule is in the instructions too, with the clearest case named.
    assert '"tell me about yourself"' in system
    assert "A denial is a claim too" in system
    # A logistics question is the grader's call.
    _, user = prompts.session_grade(transcript, "", _exchange("logistics"), replay, None)
    assert "yours to judge" in user


def test_the_judge_is_told_which_side_ended_the_answer_against_the_rules():
    ended = {"quick": "I am a cloud engineer.", "verdict": True, "quick_only": True}
    went_on = {"quick": "I came up through operations.", "verdict": False, "primary": "Then..."}
    system, user = prompts.judge(
        profile="",
        context="",
        question="Tell us about yourself",
        a=ended,
        b=went_on,
        kind="experience",
    )
    assert '<question kind="experience">' in user
    assert "A claimed to be the whole answer, which the rules do not allow" in user
    assert "B said more was needed, which is right" in user
    assert "Nor the shorter one for being shorter" in _unwrapped(system)
    # Where the rules say nothing, the judge is told it is their call.
    _, user = prompts.judge(
        profile="", context="", question="Contractor?", a=ended, b=went_on, kind="logistics"
    )
    assert "yours to judge" in user


def test_the_rubric_anchors_length_in_both_directions():
    assert "a minute or two" in prompts.RUBRIC
    assert "as much a fault as rambling" in prompts.RUBRIC


def test_intake_is_told_what_the_kinds_mean():
    system, _ = prompts.segment(parse(TRANSCRIPT))
    assert '("tell me about yourself" is one)' in system
    assert "logistics for a single fact" in _unwrapped(system)
