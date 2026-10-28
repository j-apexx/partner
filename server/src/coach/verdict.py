"""What the pre-answer's own rules say about its verdict, decided from the kind of question.

The pre-answer prompt (``QUICK_OUTPUT_CONTRACT`` in ``contracts.py``) reserves COMPLETE for a
handful of turns: small talk, a single fact about the candidate (where they are based, their
notice, contractor or employee), and an interviewer who has asked nothing yet. Everything about
how something works, how the candidate would build, fix or decide something, or their
experience beyond a single fact is a MORE, "however short an answer you could give it". The
asymmetry is the contract's whole argument: a wrong COMPLETE leaves the candidate in front of
the interviewer with two sentences and nothing behind them.

The coach's grader and judge are models, and a model likes a polished two-sentence pitch: shown
"tell me about your background" answered by a COMPLETE and fifty words, it called the verdict
right and the answer better than the candidate's real minute on their career (run 2ff4a5d7,
question 1). So for the kinds of question the contract names, the verdict is decided here, from
the question's kind, and the model is told the decision rather than asked for one. For a
logistics question, or small talk, it is still the model's call: whether "are you a contractor"
was one fact or deserved more is a judgement.
"""

from __future__ import annotations

#: Kinds of question the pre-answer's rules never let it end: anything about how something
#: works or would be done, how the candidate handled a situation, or their background and past
#: work. A single fact about the candidate is ``logistics``; small talk and "any questions for
#: us?" are ``other``; the intake prompt draws the line in the same place.
NEEDS_MORE = frozenset({"technical", "system_design", "behavioral", "experience"})

KIND_LABEL = {
    "technical": "a technical question",
    "system_design": "a system design question",
    "behavioral": "a behavioural question",
    "experience": "a question about the candidate's experience",
    "logistics": "a logistics question",
    "other": "small talk or a question of another kind",
}


def verdict_by_rule(kind: str | None, verdict: bool | None) -> bool | None:
    """Whether ``verdict`` (True for COMPLETE, False for MORE) was right on a question of
    ``kind``, where the pre-answer's rules decide it; None where they leave it to judgement
    (a logistics or other question) or there was no verdict."""
    if verdict is None or kind not in NEEDS_MORE:
        return None
    return verdict is False


def explain(kind: str | None, verdict: bool | None) -> str:
    """One or two sentences for a grader or judge: what the rules say about this verdict."""
    label = KIND_LABEL.get(kind or "", "a question of another kind")
    right = verdict_by_rule(kind, verdict)
    if verdict is None:
        return f"This is {label}; the pre-answer gave no verdict."
    if right is False:
        return (
            f"This is {label}. By the pre-answer's own rules a COMPLETE here is wrong: those "
            "sentences are the whole of what the candidate would have said, with nothing behind "
            "them, so grade them as the whole answer to the question, not as an opening."
        )
    if right is True:
        return f"This is {label}; by the pre-answer's own rules MORE is right here."
    return (
        f"This is {label}, so whether the verdict was right is yours to judge: COMPLETE is "
        "right for small talk or a single fact about the candidate, and wrong when the question "
        "deserved more than two or three sentences."
    )
