"""The verification gate: when a rewritten prompt set counts as better."""

from __future__ import annotations

from coach.gate import QuestionResult, decide, looks_like_markdown


def q(key, base, cand, winners, split="train", **extra):
    return QuestionResult(
        key=key,
        split=split,
        baseline_scores=base,
        candidate_scores=cand,
        winners=winners,
        **extra,
    )


GOOD = [
    q("q1", [5, 5], [7, 7], ["candidate", "candidate"]),
    q("q2", [6, 6], [7, 7], ["candidate", "tie"]),
    q("q3", [6, 6], [6.5, 6.5], ["candidate", "baseline"], split="holdout"),
]


def test_a_clear_improvement_passes():
    result = decide(GOOD)
    assert result.passed, result.reasons
    assert result.metrics["wins"] == 4 and result.metrics["decided"] == 5


def test_too_few_wins_fails():
    result = decide([q("q1", [5, 5], [7, 7], ["candidate", "baseline", "baseline"])])
    assert not result.passed
    assert any("comparisons" in reason for reason in result.reasons)


def test_a_small_gain_fails():
    result = decide([q("q1", [6, 6], [6.2, 6.2], ["candidate", "candidate"])])
    assert not result.passed
    assert any("mean score gain" in reason for reason in result.reasons)


def test_one_question_collapsing_fails_even_when_the_average_is_up():
    results = [
        q("q1", [4, 4], [9, 9], ["candidate", "candidate"]),
        q("q2", [4, 4], [9, 9], ["candidate", "candidate"]),
        q("q3", [8, 8], [6, 6], ["baseline", "baseline"]),
    ]
    result = decide(results)
    assert not result.passed
    assert any("q3 dropped" in reason for reason in result.reasons)


def test_a_rewrite_that_only_fits_its_own_interview_fails():
    results = [
        q("q1", [4, 4], [8, 8], ["candidate", "candidate"]),
        q("q2", [4, 4], [8, 8], ["candidate", "candidate"]),
        q("h1", [7, 7], [6, 6], ["baseline", "candidate"], split="holdout"),
    ]
    result = decide(results)
    assert not result.passed
    assert any("held-out" in reason for reason in result.reasons)


def test_earlier_runs_questions_must_not_get_worse():
    results = GOOD + [q("r1", [7, 7], [6.5, 6.5], ["tie", "tie"], split="regression")]
    assert any("earlier runs" in reason for reason in decide(results).reasons)


def test_losing_the_verdict_line_fails():
    results = [
        q(
            "q1",
            [5, 5],
            [8, 8],
            ["candidate", "candidate"],
            baseline_verdict_parsed=[True, True],
            candidate_verdict_parsed=[False, True],
        )
    ]
    assert any("verdict line" in reason for reason in decide(results).reasons)


def test_a_set_that_never_had_a_verdict_line_is_not_held_to_one():
    results = [
        q(
            "q1",
            [5, 5],
            [8, 8],
            ["candidate", "candidate"],
            baseline_verdict_parsed=[False, False],
            candidate_verdict_parsed=[False, False],
        )
    ]
    assert decide(results).passed


def test_markdown_answers_fail():
    results = [
        q(
            "q1",
            [5, 5],
            [8, 8],
            ["candidate", "candidate"],
            baseline_markdown=[False, False],
            candidate_markdown=[True, False],
        )
    ]
    assert any("markdown" in reason for reason in decide(results).reasons)


def test_nothing_decided_fails():
    assert not decide([q("q1", [5], [8], ["tie", "tie"])]).passed
    assert not decide([]).passed


def test_markdown_detection():
    assert looks_like_markdown("## Approach\nWe start")
    assert looks_like_markdown("Two things:\n- caching\n- sharding")
    assert looks_like_markdown("It was **critical** to")
    assert not looks_like_markdown("I'd start with the cache - it's the cheapest win.")
