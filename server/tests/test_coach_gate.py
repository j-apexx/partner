"""The verification gate: when a rewritten prompt set counts as better."""

from __future__ import annotations

from coach.gate import QUICK_BUDGET, QuestionResult, decide, describe, looks_like_markdown, register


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


# ------------------------------------------------------------------ the register

RECITED = (
    "We cut p95 latency from 412.5 milliseconds to 84.3 on Postgres 14.3, Kafka 3.6 and Python "
    "3.11, a 79.6% drop, using Redis, Datadog, PagerDuty, Terraform and ArgoCD across 1.27.3."
)
SAID = (
    "We got p95 down from about 400 milliseconds to under 100. Most of that was partitioning "
    "the entries table and moving reporting onto a replica."
)


def test_the_register_counts_what_sounds_recited():
    recited, said = register(RECITED), register(SAID)
    assert recited["numbers"] > said["numbers"]
    assert recited["decimals"] == 1 and said["decimals"] == 0
    assert recited["versions"] >= 3 and said["versions"] == 0
    # "p95" counts as a name: the counts are approximate, and compared like for like.
    assert recited["names"] >= 7 and said["names"] <= 1
    # A capitalised sentence start is not a name, and neither is "I".
    assert register("Yes. I would start with the cache.")["names"] == 0
    # A bare "2.5" is a figure; "1.27.3" and "Postgres 14.3" are versions.
    assert register("It took about 2.5 weeks.")["versions"] == 0
    assert register("It took about 2.5 weeks.")["numbers"] == 1
    long = " ".join(["word"] * 35) + ". Short one."
    assert register(long)["long_sentences"] == 1 and register(long)["sentences"] == 2
    assert "about 14s spoken" in describe(register(" ".join(["w"] * 35)))


def with_register(base_texts, cand_texts, **extra):
    return q(
        "q1",
        [6, 6],
        [8, 8],
        ["candidate", "candidate"],
        baseline_register=[register(t) for t in base_texts],
        candidate_register=[register(t) for t in cand_texts],
        **extra,
    )


def test_answers_that_drift_towards_recital_fail_however_well_they_score():
    result = decide([with_register([SAID, SAID], [RECITED, RECITED])])
    assert not result.passed
    reasons = " ".join(result.reasons)
    assert "numbers per 100 words" in reasons
    assert "product names per 100 words" in reasons
    assert "version numbers" in reasons and "decimal percentages" in reasons
    assert result.metrics["register"]["numbers_per_100"]["candidate"] > 4


def test_answers_that_sound_said_pass_the_register():
    assert decide([with_register([SAID, SAID], [SAID, SAID])]).passed
    # Fewer numbers than before is always fine.
    assert decide([with_register([RECITED, RECITED], [SAID, SAID])]).passed


def test_a_baseline_already_over_the_ceiling_may_not_get_worse():
    worse = RECITED + " Also 3.2% of 1,204 requests on 4 of 12 nodes at 99.95% uptime."
    assert not decide([with_register([RECITED, RECITED], [worse, worse])]).passed
    # ... but holding steady within the slack is not a regression.
    assert decide([with_register([RECITED, RECITED], [RECITED, RECITED])]).passed


def test_long_answers_fail_the_budget():
    short = " ".join(["word"] * 120) + "."
    long = " ".join(["word"] * 400) + "."
    result = decide([with_register([short, short], [long, long])])
    assert any("words per answer" in r for r in result.reasons)
    # A design walk-through can run past the ceiling when the baseline already did.
    assert decide([with_register([long, long], [long, long])]).passed


def test_the_pre_answer_budget_allows_no_numbers():
    base = "Yes, I would start with the cache, because it is the cheapest win."
    cand = "Yes, I would start with the cache: it cut p95 by 43.5% last time on Redis 7.2."
    result = decide([with_register([base, base], [cand, cand])], budget=QUICK_BUDGET)
    assert not result.passed
    assert any("decimal percentages" in r for r in result.reasons)
    assert decide([with_register([base, base], [base, base])], budget=QUICK_BUDGET).passed


def test_a_small_held_out_drop_is_judge_noise_not_a_regression():
    results = [
        q("q1", [4, 4], [8, 8], ["candidate", "candidate"]),
        q("h1", [7, 7], [6.8, 6.8], ["tie", "tie"], split="holdout"),
    ]
    assert decide(results).passed
    results[1] = q("h1", [7, 7], [6.5, 6.5], ["tie", "tie"], split="holdout")
    assert any("held-out" in reason for reason in decide(results).reasons)


def test_a_drop_in_one_pair_only_is_judge_noise():
    # The same baseline answer scores a point apart from one judgment to the next, so one pair
    # out of two finding a question two points worse is not the rewrite's doing.
    results = [
        q("q1", [6, 6], [8, 8], ["candidate", "candidate"]),
        q("q2", [6, 6], [8, 8], ["candidate", "candidate"]),
        q("q3", [8, 8], [5, 8], ["baseline", "tie"]),
    ]
    result = decide(results)
    assert not any("q3 dropped" in reason for reason in result.reasons), result.reasons
    assert result.metrics["worst_question"] == "q3" and result.metrics["worst_gain"] == 0.0
    # Both pairs agreeing on the drop is a drop.
    results[2] = q("q3", [8, 8], [5, 6], ["baseline", "baseline"])
    result = decide(results)
    assert any("q3 dropped -2.00 in all 2 of its comparisons" in r for r in result.reasons)
    # With a single pair, that pair decides.
    results[2] = q("q3", [8], [5], ["baseline"])
    assert any("q3 dropped -3.00;" in r for r in decide(results).reasons)


def test_answers_that_start_asking_the_interviewer_fail():
    plain = "I would start with the cache, because it is the cheapest win."
    asking = plain + "\nHave you run into cache invalidation problems on your side?"
    assert register(asking)["asks_back"] == 1 and register(plain)["asks_back"] == 0
    assert "ends with a question back" in describe(register(asking))
    # One answer in ten asking is within what the contract allows for a cut-off question.
    few = [asking] + [plain] * 19
    assert decide([with_register([plain] * 20, few)]).passed
    # One in five is the prompt drifting.
    many = [asking] * 4 + [plain] * 16
    result = decide([with_register([plain] * 20, many)])
    assert any("ending with a question back" in r for r in result.reasons), result.reasons
    # A pre-answer may never ask.
    quick = with_register([plain] * 20, [asking] * 2 + [plain] * 18)
    assert any("pre-answers ending" in r for r in decide([quick], QUICK_BUDGET).reasons)
