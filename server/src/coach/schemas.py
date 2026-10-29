"""What the coach's model is asked to reply with, one pydantic model per kind of call.

Kept small and flat on purpose: providers' structured-output modes handle a plain object of
strings, numbers, enums and arrays well and anything cleverer badly. Scores are 1-10 numbers
the gate does arithmetic on, so they are clamped here rather than trusted.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, Field


def _clamp(value: object) -> object:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return value
    return min(10.0, max(1.0, number))


Score = Annotated[float, BeforeValidator(_clamp)]


class Scores(BaseModel):
    """The rubric. Each 1-10; see ``prompts.RUBRIC`` for what each means."""

    directness: Score
    depth: Score
    specificity: Score
    structure: Score
    seniority: Score
    #: Sounds like a person recalling their own work, not like documentation read aloud.
    credibility: Score


# ------------------------------------------------------------------ intake


class ProposedExchange(BaseModel):
    question_turns: list[int]
    answer_turns: list[int]
    reaction_turn: int | None = None
    kind: Literal["technical", "system_design", "behavioral", "experience", "logistics", "other"]
    topic: str = Field(description="Three to six words")
    question: str = Field(
        description="What the candidate was asked to respond to, in one sentence that stands on "
        "its own -- for a follow-up, with the facts it builds on"
    )


class Exchanges(BaseModel):
    exchanges: list[ProposedExchange]


# ------------------------------------------------------------------ overview


class Overview(BaseModel):
    role: str
    interview_type: str
    interviewer_style: str
    topics: list[str]
    went_well: list[str]
    went_badly: list[str]
    outcome_signals: str = Field(description="What the interviewer's behaviour suggests")
    summary: str
    overall: Score


# ------------------------------------------------------------------ grading the candidate


class Highlight(BaseModel):
    quote: str = Field(description="Words copied exactly from the transcript")
    kind: Literal["strength", "weakness", "missed"]
    comment: str


class Reaction(BaseModel):
    signal: Literal["positive", "neutral", "probing", "sceptical", "moved_on", "none"]
    evidence: str = Field(description="The interviewer's words it is read from, or empty")
    reading: str


class HumanGrade(BaseModel):
    scores: Scores
    overall: Score
    reaction: Reaction
    highlights: list[Highlight]
    summary: str
    better: str = Field(description="What a strong senior answer would have done differently")


# ------------------------------------------------------------------ grading the session

FailureTag = Literal[
    "missed_the_question",
    "too_long",
    "too_short",
    "generic",
    "invented_facts",
    "not_speakable",
    "weak_structure",
    "no_tradeoffs",
    "no_ownership",
    "wrong_verdict",
    "too_hedged",
    "technically_wrong",
    # The recital register: what makes an interviewer suspect the answer is being read.
    "over_precise",
    "sounds_scripted",
    "name_dropping",
    "overconfident",
]


class SessionGrade(BaseModel):
    scores: Scores
    overall: Score
    versus_candidate: Literal["session", "candidate", "tie"]
    versus_reason: str
    invented_facts: list[str] = Field(
        description="Claims about the candidate's own history that the profile does not support"
    )
    verdict_right: bool | None = Field(
        description="Whether the pre-answer was right about being the whole answer; null if it "
        "gave no verdict"
    )
    failure_tags: list[FailureTag]
    senior_answer: str = Field(description="What a strong senior candidate would say, as speech")
    notes: str


# ------------------------------------------------------------------ rewriting


class Change(BaseModel):
    change: str
    why: str
    addresses: list[int] = Field(description="Exchange numbers this change is meant to fix")


class LeftAlone(BaseModel):
    exchange: int = Field(description="A picked exchange number that no change addresses")
    why: str = Field(description="One line: why no change was aimed at it")


class ProfileSuggestion(BaseModel):
    suggestion: str
    why: str


class Rewrite(BaseModel):
    answer_contract: str
    quick_contract: str
    changelog: list[Change]
    left_alone: list[LeftAlone]
    profile_suggestions: list[ProfileSuggestion]


# ------------------------------------------------------------------ verification


class PairJudgment(BaseModel):
    """One blind comparison, judged twice: the pre-answers, and the full answers. The two
    prompts are verified -- and approved -- separately, so each needs its own verdict."""

    quick_winner: Literal["A", "B", "tie"]
    quick_a: Score
    quick_b: Score
    a_verdict_right: bool | None
    b_verdict_right: bool | None
    quick_reason: str
    #: Null when either side has no full answer (its pre-answer ended the answer).
    winner: Literal["A", "B", "tie"] | None = None
    a: Score | None = None
    b: Score | None = None
    reason: str = ""
