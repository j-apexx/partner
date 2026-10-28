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
- no single question drops by more than :data:`MAX_QUESTION_DROP` in every one of its
  comparisons -- one bad pair out of two is judge noise, not a drop;
- on the held-out questions (never shown to the rewriter) and on the regression questions (from
  this set's earlier runs) it does not get worse on average, within :data:`MAX_SPLIT_DROP` of
  judge noise -- the guard against a rewrite that only fits the interview it was written from;
- the pre-answer's verdict line still parses about as often as before, and is right about as
  often as before;
- the answers have not started coming back as markdown;
- the answers have not started ending with a question back to the interviewer;
- the answers have not drifted towards recital: no longer, no more numbers, decimals, version
  numbers or product names per answer, and no more sentences too long to say in a breath, than
  before -- and never many (:data:`ANSWER_BUDGET`, :data:`QUICK_BUDGET`).

That last rule exists because the judge is a model, and models like answers that read like
documentation: exact figures, feature lists, a product name in every sentence. An interviewer
hears that register as recited and doubts the rest of the answer. The rubric says so to the
judge, and this measures it, so a rewrite cannot win by being more encyclopaedic. The counts
are approximate -- a capitalised word is taken for a product name, a bare number for a figure
-- which is fine for a *comparison* between two prompt sets on the same questions.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from statistics import mean
from typing import Literal

MIN_WIN_RATE = 0.6
MIN_MEAN_GAIN = 0.5
#: A question has dropped by this much only when every one of its comparisons says so. Two
#: judge scores of the *same* answer differ by about 0.8 on average (measured on run 67bb2b10:
#: 12 judgments of each baseline answer), so the worse of two pairs is under -1.5 on one
#: question in seventeen two times in five for a rewrite that changed nothing; the milder of
#: the two is a drop both replays agree on.
MAX_QUESTION_DROP = 1.5
#: How much the held-out and regression questions may drop on average before it counts as
#: getting worse. Two judge scores per question on a 1-10 scale are noisy by about this much, so
#: a neutral rewrite would otherwise fail a small holdout half the time.
MAX_SPLIT_DROP = 0.25
#: The verdict line may parse a little less often than before, but never under this.
MIN_VERDICT_PARSE_RATE = 0.95
#: Markdown in answers: no more often than before, and never often.
MAX_MARKDOWN_RATE = 0.05
#: Speaking rate the word counts are read at, for the messages.
WORDS_PER_MINUTE = 150
#: A sentence longer than this is hard to say in one breath, read off a screen.
LONG_SENTENCE_WORDS = 30

Split = Literal["train", "holdout", "regression"]
Winner = Literal["candidate", "baseline", "tie"]


# ------------------------------------------------------------------ the register of an answer

_NUMBER = re.compile(r"(?<![A-Za-z\d.])\d[\d,]*(?:\.\d+)?")
_DECIMAL_PERCENT = re.compile(r"\b\d+\.\d+\s*(?:%|percent\b|per cent\b)")
#: "Postgres 14.3", "Python 3.11", "v1.27", "1.27.3": a version said to the minor number. A
#: bare "2.5" is a figure, not a version, unless it has a third part.
_VERSION = re.compile(
    r"\b[A-Z][A-Za-z+#]*\s+v?\d+(?:\.\d+)+\b|\bv\d+(?:\.\d+)+\b|(?<![\w.])\d+(?:\.\d+){2,}\b"
)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_WORD = re.compile(r"[A-Za-z][\w+#.-]*")
#: Capitalised words that are not names: the pronoun and its contractions, and words that
#: start a sentence are skipped by position rather than listed.
_NOT_NAMES = frozenset({"i", "i'm", "i'd", "i've", "i'll", "ok", "okay", "yes", "no"})


def register(text: str) -> dict:
    """Counts of what makes an answer read as recited rather than said: its length, its
    numbers, decimal percentages, version numbers, product names, over-long sentences, and
    whether it ends by asking the interviewer something."""
    words = text.split()
    sentences = [s for s in _SENTENCE_END.split(text.strip()) if s.strip()]
    last_line = text.strip().rsplit("\n", 1)[-1].strip()
    names: set[str] = set()
    for sentence in sentences:
        for i, token in enumerate(_WORD.findall(sentence)):
            if i == 0 or token.lower() in _NOT_NAMES:
                continue
            inner_capital = any(ch.isupper() for ch in token[1:])
            has_digit = any(ch.isdigit() for ch in token)
            if token[0].isupper() or inner_capital or has_digit:
                names.add(token.lower().rstrip("."))
    return {
        "words": len(words),
        "numbers": len(_NUMBER.findall(text)),
        "decimals": len(_DECIMAL_PERCENT.findall(text)),
        "versions": len(_VERSION.findall(text)),
        "names": len(names),
        "sentences": len(sentences),
        "long_sentences": sum(1 for s in sentences if len(s.split()) > LONG_SENTENCE_WORDS),
        # A question back hands the floor to the interviewer: the prompts forbid it, the
        # answer's one exception aside, and a rewrite can drift into it with the rule's text
        # kept word for word.
        "asks_back": 1 if last_line.endswith("?") else 0,
    }


def describe(reg: dict) -> str:
    """One line of the counts, for a prompt: what a grader or judge can check against."""
    seconds = round(reg["words"] / WORDS_PER_MINUTE * 60)
    parts = [
        f"{reg['words']} words (about {seconds}s spoken)",
        f"{reg['numbers']} numbers",
        f"{reg['names']} product or proper names",
    ]
    if reg["decimals"]:
        parts.append(f"{reg['decimals']} decimal percentages")
    if reg["versions"]:
        parts.append(f"{reg['versions']} version numbers")
    if reg["long_sentences"]:
        parts.append(f"{reg['long_sentences']} sentences over {LONG_SENTENCE_WORDS} words")
    if reg.get("asks_back"):
        parts.append("ends with a question back to the interviewer")
    return ", ".join(parts)


@dataclass(frozen=True, slots=True)
class Rule:
    """One measured thing an answer must not have more of than before, nor much of."""

    key: str
    label: str
    #: Never more than this on average, whatever the baseline had.
    ceiling: float
    #: What the candidate may exceed the baseline by: judge-free, but replays vary.
    slack: float

    def value(self, reg: dict) -> float:
        if self.key == "numbers_per_100":
            return reg["numbers"] / reg["words"] * 100 if reg["words"] else 0.0
        if self.key == "names_per_100":
            return reg["names"] / reg["words"] * 100 if reg["words"] else 0.0
        if self.key == "long_sentence_rate":
            return reg["long_sentences"] / reg["sentences"] if reg["sentences"] else 0.0
        return float(reg.get(self.key, 0))


@dataclass(frozen=True, slots=True)
class Budget:
    """What a part's answers may measure at most. The answer proper's is for a spoken answer
    of about a minute, with room for the design walk-through the contract lets run longer;
    the pre-answer's is for two or three sentences that name no numbers."""

    rules: tuple[Rule, ...]


#: The product-name slack is the widest because that count is the noisiest: two replays of the
#: same question under the same prompts differ by about three names per hundred words, and over
#: a verification of thirty questions the two sets' means differ by about half a name by chance
#: alone (measured on run 94d60f45's baseline replays). Half a name of slack failed a neutral
#: rewrite one time in six; a whole name is about two standard errors.
ANSWER_BUDGET = Budget(
    (
        Rule("words", "words per answer", ceiling=300, slack=30),
        Rule("numbers_per_100", "numbers per 100 words", ceiling=4.0, slack=0.5),
        Rule("decimals", "decimal percentages per answer", ceiling=0.25, slack=0.25),
        Rule("versions", "version numbers per answer", ceiling=0.25, slack=0.25),
        Rule("names_per_100", "product names per 100 words", ceiling=4.0, slack=1.0),
        Rule("long_sentence_rate", "share of sentences too long to say in a breath", 0.2, 0.1),
        # The contract allows one clarifying question after a full answer to a cut-off
        # question, so a few are legitimate; one answer in six asking the interviewer about
        # their environment (run 67bb2b10, round 3) is the prompt drifting.
        Rule("asks_back", "share of answers ending with a question back", 0.1, 0.1),
    )
)
QUICK_BUDGET = Budget(
    (
        Rule("words", "words per pre-answer", ceiling=80, slack=10),
        Rule("numbers_per_100", "numbers per 100 words", ceiling=1.0, slack=0.5),
        Rule("decimals", "decimal percentages per pre-answer", ceiling=0.0, slack=0.0),
        Rule("versions", "version numbers per pre-answer", ceiling=0.0, slack=0.0),
        Rule("names_per_100", "product names per 100 words", ceiling=3.0, slack=1.0),
        Rule("long_sentence_rate", "share of sentences too long to say in a breath", 0.2, 0.1),
        # One in thirty is a replay's slip; two is the prompt.
        Rule("asks_back", "share of pre-answers ending with a question back", 0.0, 0.05),
    )
)


# ------------------------------------------------------------------ the decision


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
    #: Per replay: :func:`register` of the answer.
    baseline_register: list[dict] = field(default_factory=list)
    candidate_register: list[dict] = field(default_factory=list)

    @property
    def gain(self) -> float:
        if not self.baseline_scores or not self.candidate_scores:
            return 0.0
        return mean(self.candidate_scores) - mean(self.baseline_scores)

    @property
    def agreed_gain(self) -> float:
        """The gain every comparison of this question agrees on: the best pair's. A drop is
        only as deep as the mildest pair says, so one pair's bad replay or harsh judgment does
        not fail the question on its own; with a single pair it is that pair's gain."""
        pairs = list(zip(self.candidate_scores, self.baseline_scores, strict=False))
        if not pairs:
            return 0.0
        return max(cand - base for cand, base in pairs)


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


def _fmt(value: float) -> str:
    return f"{value:.0f}" if value == int(value) and value >= 10 else f"{value:.2g}"


def decide(results: list[QuestionResult], budget: Budget = ANSWER_BUDGET) -> GateResult:
    """Pass or fail, with every reason it failed and the numbers behind it."""
    reasons: list[str] = []
    winners = [w for r in results for w in r.winners]
    decided = [w for w in winners if w != "tie"]
    wins = sum(1 for w in decided if w == "candidate")
    win_rate = wins / len(decided) if decided else 0.0
    gains = [r.gain for r in results if r.baseline_scores and r.candidate_scores]
    mean_gain = mean(gains) if gains else 0.0
    worst = min(results, key=lambda r: r.agreed_gain, default=None)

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
    if worst is not None and worst.agreed_gain < -MAX_QUESTION_DROP:
        pairs = len(worst.winners)
        reasons.append(
            f"question {worst.key} dropped {worst.agreed_gain:+.2f}"
            + (f" in all {pairs} of its comparisons" if pairs > 1 else "")
            + f"; at most -{MAX_QUESTION_DROP:.1f}"
        )
    if holdout_gain is not None and holdout_gain < -MAX_SPLIT_DROP:
        reasons.append(f"held-out questions got worse ({holdout_gain:+.2f})")
    if regression_gain is not None and regression_gain < -MAX_SPLIT_DROP:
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

    base_reg, cand_reg = flat("baseline_register"), flat("candidate_register")
    register_metrics: dict = {}
    for rule in budget.rules:
        base = mean(rule.value(r) for r in base_reg) if base_reg else None
        cand = mean(rule.value(r) for r in cand_reg) if cand_reg else None
        register_metrics[rule.key] = {
            "baseline": None if base is None else round(base, 3),
            "candidate": None if cand is None else round(cand, 3),
            "ceiling": rule.ceiling,
        }
        if base is None or cand is None:
            continue
        if cand > max(base + rule.slack, rule.ceiling):
            reasons.append(
                f"{rule.label}: {_fmt(cand)}, up from {_fmt(base)}; at most "
                f"{_fmt(max(base + rule.slack, rule.ceiling))}"
            )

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
            "worst_gain": round(worst.agreed_gain, 3) if worst is not None else None,
            "holdout_gain": None if holdout_gain is None else round(holdout_gain, 3),
            "regression_gain": None if regression_gain is None else round(regression_gain, 3),
            "verdict_parse_rate": {"baseline": base_parse, "candidate": cand_parse},
            "verdict_right_rate": {"baseline": base_right, "candidate": cand_right},
            "markdown_rate": {"baseline": base_md, "candidate": cand_md},
            "register": register_metrics,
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
