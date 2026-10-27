"""Whether a rewritten prompt set has earned its place: the verification gate.

Pure, deliberately. The coach's model proposes; this decides, from numbers, and the same
numbers always get the same answer. That is what lets the coach say a rewrite is *verified*
rather than merely believed: every candidate the user is offered has beaten the prompts it would
replace on fresh replays, judged blind, without getting worse anywhere that matters.

For each question in the verification, the baseline (the set as it is) and the candidate were
each replayed twice, and the two pairs judged blind, once with the candidate shown first and
once second (so a judge that prefers whichever answer it reads first cancels out). Each replay
was also scored on the rubric. The rules, all of which must hold:

- the candidate wins at least :data:`MIN_WIN_RATE` of the comparisons that had a winner;
- its mean rubric score is up by at least :data:`MIN_MEAN_GAIN`;
- no single question drops by more than :data:`MAX_QUESTION_DROP`;
- on the held-out questions (never shown to the rewriter) and on the regression questions (from
  this set's earlier runs) it does not get worse on average -- the guard against a rewrite that
  only fits the interview it was written from;
- the pre-answer's verdict line still parses about as often as before, and is right about as
  often as before;
- the answers have not started coming back as markdown.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from statistics import mean
from typing import Literal

MIN_WIN_RATE = 0.6
MIN_MEAN_GAIN = 0.5
MAX_QUESTION_DROP = 1.5
#: The verdict line may parse a little less often than before, but never under this.
MIN_VERDICT_PARSE_RATE = 0.95
#: Markdown in answers: no more often than before, and never often.
MAX_MARKDOWN_RATE = 0.05

Split = Literal["train", "holdout", "regression"]
Winner = Literal["candidate", "baseline", "tie"]


@dataclass(slots=True)
class QuestionResult:
    """One question's verification: rubric scores per replay, and the judged pairs."""

    key: str
    split: Split
    baseline_scores: list[float]
    candidate_scores: list[float]
    winners: list[Winner]
    #: Per replay: did the pre-answer give a verdict at all.
    baseline_verdict_parsed: list[bool] = field(default_factory=list)
    candidate_verdict_parsed: list[bool] = field(default_factory=list)
    #: Per replay: was the verdict right, as judged; None when there was none to judge.
    baseline_verdict_right: list[bool | None] = field(default_factory=list)
    candidate_verdict_right: list[bool | None] = field(default_factory=list)
    baseline_markdown: list[bool] = field(default_factory=list)
    candidate_markdown: list[bool] = field(default_factory=list)

    @property
    def gain(self) -> float:
        if not self.baseline_scores or not self.candidate_scores:
            return 0.0
        return mean(self.candidate_scores) - mean(self.baseline_scores)


@dataclass(slots=True)
class GateResult:
    passed: bool
    reasons: list[str]
    metrics: dict

    def to_json(self) -> dict:
        return asdict(self)


def _rate(values: list[bool]) -> float | None:
    return sum(values) / len(values) if values else None


def _right_rate(values: list[bool | None]) -> float | None:
    judged = [v for v in values if v is not None]
    return sum(judged) / len(judged) if judged else None


def decide(results: list[QuestionResult]) -> GateResult:
    """Pass or fail, with every reason it failed and the numbers behind it."""
    reasons: list[str] = []
    winners = [w for r in results for w in r.winners]
    decided = [w for w in winners if w != "tie"]
    wins = sum(1 for w in decided if w == "candidate")
    win_rate = wins / len(decided) if decided else 0.0
    gains = [r.gain for r in results if r.baseline_scores and r.candidate_scores]
    mean_gain = mean(gains) if gains else 0.0
    worst = min(results, key=lambda r: r.gain, default=None)

    def split_gain(split: str) -> float | None:
        values = [r.gain for r in results if r.split == split]
        return mean(values) if values else None

    holdout_gain = split_gain("holdout")
    regression_gain = split_gain("regression")

    def flat(name: str) -> list:
        return [v for r in results for v in getattr(r, name)]

    base_parse = _rate(flat("baseline_verdict_parsed"))
    cand_parse = _rate(flat("candidate_verdict_parsed"))
    base_right = _right_rate(flat("baseline_verdict_right"))
    cand_right = _right_rate(flat("candidate_verdict_right"))
    base_md = _rate(flat("baseline_markdown")) or 0.0
    cand_md = _rate(flat("candidate_markdown")) or 0.0

    if not decided:
        reasons.append("no comparison had a winner")
    elif win_rate < MIN_WIN_RATE:
        reasons.append(
            f"won {wins} of {len(decided)} comparisons ({win_rate:.0%}); needs {MIN_WIN_RATE:.0%}"
        )
    if mean_gain < MIN_MEAN_GAIN:
        reasons.append(f"mean score gain {mean_gain:+.2f}; needs +{MIN_MEAN_GAIN:.1f}")
    if worst is not None and worst.gain < -MAX_QUESTION_DROP:
        reasons.append(
            f"question {worst.key} dropped {worst.gain:+.2f}; at most -{MAX_QUESTION_DROP:.1f}"
        )
    if holdout_gain is not None and holdout_gain < 0:
        reasons.append(f"held-out questions got worse ({holdout_gain:+.2f})")
    if regression_gain is not None and regression_gain < 0:
        reasons.append(f"questions from earlier runs got worse ({regression_gain:+.2f})")
    if cand_parse is not None and base_parse is not None:
        floor = min(MIN_VERDICT_PARSE_RATE, base_parse)
        if cand_parse < floor:
            reasons.append(
                f"the pre-answer's verdict line parsed {cand_parse:.0%} of the time; "
                f"needs {floor:.0%}"
            )
    if cand_right is not None and base_right is not None and cand_right < base_right - 0.1:
        reasons.append(
            f"the pre-answer's verdict was right {cand_right:.0%} of the time, "
            f"down from {base_right:.0%}"
        )
    if cand_md > max(base_md, MAX_MARKDOWN_RATE):
        reasons.append(f"{cand_md:.0%} of answers came back as markdown")

    return GateResult(
        passed=not reasons,
        reasons=reasons,
        metrics={
            "questions": len(results),
            "comparisons": len(winners),
            "decided": len(decided),
            "wins": wins,
            "win_rate": round(win_rate, 3),
            "mean_gain": round(mean_gain, 3),
            "worst_question": worst.key if worst is not None else None,
            "worst_gain": round(worst.gain, 3) if worst is not None else None,
            "holdout_gain": None if holdout_gain is None else round(holdout_gain, 3),
            "regression_gain": None if regression_gain is None else round(regression_gain, 3),
            "verdict_parse_rate": {"baseline": base_parse, "candidate": cand_parse},
            "verdict_right_rate": {"baseline": base_right, "candidate": cand_right},
            "markdown_rate": {"baseline": base_md, "candidate": cand_md},
        },
    )


def score(result: GateResult) -> float:
    """How good a verification was, to pick the best of several candidates: passing first,
    then the mean gain, then the win rate."""
    return (
        (1.0 if result.passed else 0.0) * 100
        + result.metrics["mean_gain"] * 10
        + (result.metrics["win_rate"])
    )


_MARKDOWN = re.compile(r"^\s*(#{1,6}\s|\|.*\|\s*$|[-*+]\s+\S|\d+\.\s+\S)|\*\*\S", re.MULTILINE)


def looks_like_markdown(text: str) -> bool:
    """Headings, tables, bullet or numbered lists, or bold: things a candidate cannot say."""
    return bool(_MARKDOWN.search(text))
