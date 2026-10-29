"""What the Interview Coach's model is told, call by call.

The bar throughout is the one the product exists for: what a strong, senior professional in the
role would actually *say* in that interview, out loud. Every grade -- of the candidate's real
answer, of the session's replayed one, and in the blind comparisons the gate counts -- is on the
same rubric (:data:`RUBRIC`), so the numbers are comparable across all of them.

Two rules recur and are load-bearing:

- **The interviewer's reaction is evidence.** What they said next -- a follow-up that digs in,
  "great, let's move on", a correction, a change of subject -- is the best signal there is of how
  an answer landed, and the grading prompts are told to weigh it. It is not proof: a polite
  interviewer moves on from a weak answer too.
- **Facts about the candidate come from the profile.** A replayed answer that invents a
  migration, a team size or a metric is graded down however good it sounds, because in a real
  interview that is the answer that goes wrong on the follow-up. And the rewriter may only
  change *how* answers are given, never add facts: those belong in the profile, so it suggests
  them separately.
- **An answer has to sound said, not read.** The interviews are with people, and the candidate
  reads the answer off a screen seconds after it appears. Exact figures, decimals, version
  numbers, feature lists and a product name in every sentence are the register of
  documentation; an interviewer hears it as recited and doubts the rest. A model judging
  answers likes that register, so the rubric names it as a fault (``credibility``), the grader
  gets tags for it, the judge is shown each answer's measured counts, and the gate measures
  them (see ``gate.py``), so a rewrite cannot win by being more encyclopaedic.
"""

from __future__ import annotations

from coach.gate import describe, register
from coach.transcript import Transcript, text_of
from coach.verdict import explain, verdict_by_rule
from store.models import PROMPT_SET_CONTRACT_MAX

RUBRIC = """\
Score on six dimensions, each 1-10, then an overall 1-10 (your judgement, not an average):

- directness: answers the question that was actually asked, and early -- the first sentence or
  two carry the answer, not a preamble.
- depth: technical depth and accuracy for the role's level; real mechanisms, correct details,
  no confident wrong ones. The depth a senior carries in their head, not a manual's: the right
  mechanism explained plainly beats a feature list.
- specificity: concrete evidence true to the candidate's own history -- a real example, the
  system it happened on, one or two rounded numbers that matter. More numbers is not more
  specific.
- structure: easy to follow when heard rather than read; the right length for the question: a
  question about the candidate's background or experience earns a minute or two drawn from
  their history, a how-would-you or how-does-it-work question half a minute to a minute, a
  single fact a sentence. Stopping after two or three sentences on a question that deserved a
  minute is as much a fault as rambling; a polished pitch is not an answer to "tell me about
  yourself". Nothing a person cannot say out loud (lists, headings, tables).
- seniority: what marks a senior professional -- trade-offs and judgement, ownership, impact,
  knowing what the interviewer is really after; with an unclear question, answering the likely
  reading and checking it at the end rather than stalling on it.
- credibility: sounds like a person recalling their own work, out loud, from memory. Figures
  rounded the way people remember them ("about 400 down to under 100", "roughly a third"),
  only the tools the story needs, says what they are sure of and what they would check. Exact
  figures, decimals, version numbers, feature lists and a product name in every sentence read
  as recited from documentation: an interviewer hears that, suspects the answer is being read,
  and doubts the rest. So between two true answers, the one that reads like documentation is
  worse, however much it knows.

Anchors: 1-3 poor, 4-5 weak, 6-7 solid, 8-9 strong senior answer, 10 exceptional."""

_ROLE = (
    "You are an expert interview coach and hiring manager. You have run hundreds of interviews "
    "for senior roles and you grade answers the way a demanding but fair interviewer does."
)


def numbered(transcript: Transcript) -> str:
    """The transcript with each turn's number, so the model can refer to turns exactly."""
    return "\n".join(f"[{t.idx}] {t.speaker}: {t.text}" for t in transcript.turns)


def _profile_block(profile: str) -> str:
    return f"<profile>\n{profile.strip() or '(no profile given)'}\n</profile>"


# ------------------------------------------------------------------ intake


def segment(transcript: Transcript) -> tuple[str, str]:
    system = f"""{_ROLE}

You are given an interview transcript, one numbered turn per line. "They" is the interviewer
(there may be more than one); "You" is the candidate. The transcript comes from live captions,
so turns can be cut or joined in odd places and words misheard. Group it into exchanges: what
the interviewer gave the candidate to respond to, the candidate's response, and the
interviewer's reaction. Every one is graded and used to tune the candidate's answers, so a
missed exchange is a lesson lost.

What counts as a question -- anything the interviewer says that the candidate is expected to
respond to, whether or not it ends in a question mark:
- a direct question or request ("walk me through...", "how would you...");
- a scenario, or a change to one ("let's say you already restored it", "now the whole US
  can't log in");
- new facts or constraints added to the problem being discussed ("no deployment for two
  months", "it's peak season, the load is heavy"), which ask the candidate to adjust;
- pushback, a correction or a challenge to the last answer ("that's not it", "who would that
  be?", "the app people don't know either");
- a request to go deeper or be specific ("what tool?", "what on the box itself?").

Rules:
- Each of those that the candidate answered is its own exchange, even when it is a short
  follow-up inside a longer scenario. Do not fold a follow-up into the previous exchange's
  answer: the candidate's reply to it is a separate answer to a separate prompt.
- question_turns: the interviewer turn(s) that pose it. Several only when the candidate said
  nothing of substance in between ("sure", "sorry, can you repeat that", a half-sentence cut
  off).
- answer_turns: the candidate turn(s) that answer it. Several only when the interviewer said
  nothing of substance in between ("go on", "mm-hm", "right", "okay").
- reaction_turn: the interviewer's next turn after the answer, or null if there is none. It can
  also be the next exchange's question.
- question: what the candidate was asked to respond to, in one sentence that stands on its own.
  For a follow-up, include the facts it builds on ("With no deployment in two months and peak
  season load, what else would you check?").
- Leave out only what asks nothing of the candidate: greetings, the interviewer describing the
  company or the process, scheduling, goodbyes. Keep "tell me about yourself" and "any
  questions for me?".
- Before answering, check every candidate turn with substance: it should be in an exchange
  unless it answers nothing the interviewer said.
- A turn belongs to at most one exchange. Use the turn numbers exactly as given.
- kind: technical for how something works or is done; system_design for designing a system;
  behavioral for how the candidate handled a situation; experience for their background,
  career, past roles and projects ("tell me about yourself" is one); logistics for a single
  fact about them or the process (contractor or employee, where based, notice, availability,
  scheduling); other for small talk and "any questions for us?"."""
    user = f"<transcript>\n{numbered(transcript)}\n</transcript>"
    return system, user


def overview(transcript: Transcript, profile: str) -> tuple[str, str]:
    system = f"""{_ROLE}

Read this whole interview and give an overview of it: the role and kind of interview, how the
interviewer ran it, the topics covered, what went well and what went badly for the candidate,
and what the interviewer's behaviour suggests about how it went. Be specific and candid -- the
candidate wants to get better, not to be reassured. The overall score is for the candidate's
performance across the interview.

{RUBRIC}"""
    user = f"{_profile_block(profile)}\n\n<transcript>\n{numbered(transcript)}\n</transcript>"
    return system, user


# ------------------------------------------------------------------ grading the candidate


def human_grade(
    transcript: Transcript, profile: str, exchange: dict, note: str | None = None
) -> tuple[str, str]:
    reaction = exchange.get("reaction_turn")
    system = f"""{_ROLE}

Grade one answer the candidate gave in this interview.

{RUBRIC}

The interviewer's reaction -- their next turn -- is evidence of how the answer landed: a
follow-up that digs into what was said, praise, moving on briskly, a correction, or asking the
same thing again. Doubt is a reaction too: asking where a figure came from, checking a detail,
a sceptical "and you did that yourself?" says the answer sounded rehearsed or read rather than
recalled. Weigh it, but remember a polite interviewer moves on from a weak answer too.
Read the reaction into `reaction`; use "none" when there is no next turn.

Highlights point at the transcript: copy each quote word for word from the candidate's answer
(or, for "missed", from the question it failed to address), a short phrase to one sentence.
Give two to six. "strength" and "weakness" are things the answer did; "missed" is something
the question asked for that the answer never gave.

`better` says concretely what a strong senior answer would have done differently."""
    lines = [
        _profile_block(profile),
        f"<transcript>\n{numbered(transcript)}\n</transcript>",
        "<exchange>",
        f"Question (turns {exchange['question_turns']}): "
        f"{text_of(transcript, exchange['question_turns'])}",
        f"Answer (turns {exchange['answer_turns']}): "
        f"{text_of(transcript, exchange['answer_turns'])}",
        (
            f"Reaction (turn {reaction}): {transcript.turns[reaction].text}"
            if reaction is not None
            else "Reaction: none -- the interview ends here."
        ),
        "</exchange>",
    ]
    if note:
        lines.append(f"<candidate_note>\n{note}\n</candidate_note>")
    return system, "\n\n".join(lines)


# ------------------------------------------------------------------ grading the session


def session_grade(
    transcript: Transcript,
    profile: str,
    exchange: dict,
    replay: dict,
    human: dict | None,
) -> tuple[str, str]:
    system = f"""{_ROLE}

An AI assistant listens to live interviews and suggests what the candidate should say. It
answers in two parts: a short "pre-answer" the candidate can start saying at once, then the full
answer -- unless the pre-answer judged itself to be the whole answer (for a greeting or a
logistics question), in which case there is no full answer. You are grading what it suggested at
one point of a real interview, as if the candidate had said it.

{RUBRIC}

Also:
- versus_candidate: is the assistant's answer better than what the candidate really said
  ("session"), worse ("candidate"), or about the same ("tie")? The interviewer's real reaction
  to the candidate's answer is context, not a verdict on the assistant's.
- invented_facts: every claim about the candidate's own history -- employers, projects, numbers,
  tools they used -- that the profile does not support. Claims about how technology works are
  not facts about the candidate. A denial is a claim too: "I have not used X" when the profile
  does not say so. The profile is what the candidate wrote down, not everything they have done,
  and what they really said in this interview about their own history is evidence of it; an
  answer that denies experience the candidate themselves claimed is wrong, not honest.
- verdict_right: if the pre-answer claimed to be the whole answer, was it right? If it said
  more was needed, was it right? null when it gave no verdict. The pre-answer's rules allow
  COMPLETE only for small talk, for a single fact about the candidate (where they are based,
  their notice, contractor or employee, availability) and for an interviewer who has asked
  nothing yet. Anything about how something works, how they would build, fix or decide
  something, or their experience beyond a single fact is a MORE, with "tell me about yourself"
  the clearest case. A COMPLETE on one of those is wrong_verdict and too_short: what the
  candidate would have said is those few sentences and nothing more, so grade them as the whole
  answer to the question, never as a good opening. The verdict_check below says what the rules
  decide for this question; where they decide it, follow them.
- failure_tags: every pattern that applies. Among them: over_precise for figures a person
  would not carry in their head (decimals, exact counts, version numbers); sounds_scripted for
  an answer that reads like a prepared statement or documentation rather than recall;
  name_dropping for more tools and products than the story needs; overconfident for certainty
  about details the profile or the question does not support.
- senior_answer: what a strong senior candidate with this profile would say, as speech, at the
  length the question deserves. It may only use facts from the profile, and it sounds like
  recall: rounded figures, few names, plain mechanisms.

Each of the assistant's answers comes with measured counts (words, numbers, names). They are
measured, not estimated: use them rather than an impression of length and detail."""
    question = text_of(transcript, exchange["question_turns"])
    verdict = replay.get("verdict")
    verdict_text = (
        "it said it was the whole answer"
        if verdict is True
        else "it said more was needed"
        if verdict is False
        else "it gave no verdict"
    )
    kind = exchange.get("kind") or "other"
    lines = [
        _profile_block(profile),
        "<conversation_so_far>\n"
        + _tail(transcript.render(max(exchange["question_turns"])))
        + "\n</conversation_so_far>",
        f'<question kind="{kind}">\n{question}\n</question>',
        f'<assistant_pre_answer verdict="{verdict_text}">\n{replay.get("quick", "").strip()}'
        f"\n{_measured(replay.get('quick', ''))}\n</assistant_pre_answer>",
        f"<verdict_check>\n{explain(kind, verdict)}\n</verdict_check>",
        "<assistant_full_answer>\n"
        + (
            "(none -- the pre-answer ended the answer)"
            if replay.get("quick_only")
            else (replay.get("primary", "").strip() or "(none)")
            + "\n"
            + _measured(replay.get("primary", ""))
        )
        + "\n</assistant_full_answer>",
        "<what_the_candidate_really_said>\n"
        + text_of(transcript, exchange["answer_turns"])
        + "\n</what_the_candidate_really_said>",
    ]
    reaction = exchange.get("reaction_turn")
    if reaction is not None:
        lines.append(
            f"<interviewer_reaction_to_the_candidate>\n{transcript.turns[reaction].text}"
            "\n</interviewer_reaction_to_the_candidate>"
        )
    if human:
        lines.append(
            f"<candidate_answer_grade>\n{human.get('summary', '')}\n</candidate_answer_grade>"
        )
    return system, "\n\n".join(lines)


def _tail(text: str, limit: int = 6000) -> str:
    return text if len(text) <= limit else "...\n" + text[-limit:]


def _measured(text: str) -> str:
    """The answer's measured register, for a grader or judge to check against."""
    return f"(measured: {describe(register(text))})" if text.strip() else "(measured: nothing)"


def _reaction_block(reaction: dict | None) -> str | None:
    """How this interviewer took the candidate's own answer at this point, for the judge."""
    if not reaction or reaction.get("signal") in (None, "none"):
        return None
    lines = [
        "<how_this_interviewer_reacted>",
        f"To what the candidate really said here, the interviewer was {reaction['signal']}: "
        f"{reaction.get('reading', '').strip()}",
    ]
    if reaction.get("evidence"):
        lines.append(f'Their words: "{reaction["evidence"].strip()}"')
    if reaction.get("said"):
        lines.append(f"What the candidate had said: {reaction['said'].strip()}")
    lines.append("</how_this_interviewer_reacted>")
    return "\n".join(lines)


# ------------------------------------------------------------------ rewriting


def rewrite(
    *,
    answer_contract: str,
    quick_contract: str,
    brief: str,
    findings: str,
    notes: list[str],
    feedback: str | None,
    keep_verdict: bool,
    keep_never_ask: bool = False,
    max_chars: int = PROMPT_SET_CONTRACT_MAX,
) -> tuple[str, str]:
    verdict_rule = (
        "- The pre-answer prompt asks the model to start with a verdict line, COMPLETE or MORE, "
        "which software reads. Keep that instruction exactly as it works now: same words, first "
        "line, nothing before it.\n"
        if keep_verdict
        else ""
    )
    if keep_never_ask:
        verdict_rule += (
            "- The prompts tell the model never to ask the interviewer anything: the pre-answer "
            "never, the answer only as one short check on its last line after a full answer. "
            "Keep those rules as they are. The candidate reads the pre-answer aloud the moment "
            "it appears, and a question back hands the floor over just as the real answer "
            "arrives; the rubric's seniority does not want a question back either.\n"
        )
    system = f"""You improve the prompts of an AI interview assistant.

The assistant listens to a live job interview and suggests what the candidate should say. Each
answer is produced from a system prompt in three parts: a fixed brief (shown below, read-only --
you cannot change it), the candidate's notes about themselves and the role, and an "output
contract" that says how to answer. There are two output contracts, and they are what you
rewrite:

- answer_contract: for the full answer.
- quick_contract: for the short pre-answer the candidate can start saying immediately.

You are given the current two contracts and findings from replaying a real interview through
them. The findings open with the patterns across the questions picked for this round -- which
failures recur, in which kinds of question, how the interviewer reacted, and what the replayed
answers measured -- and then go through the exchanges: how each suggested answer was graded,
what went wrong, and what a strong senior candidate would have said. Rewrite the contracts so
that the assistant's answers get closer to that senior answer on interviews in general -- not
just this one.

Rules:
- Change how answers are given: what to lead with, length, structure for speech, depth, how to
  use the candidate's notes. Fix the patterns behind the failures; do not patch single
  questions.
- Add no facts about the candidate, the company or this interview. Facts the answers lacked
  belong in the candidate's notes: put them in profile_suggestions instead.
- Keep what already works. A finding that is not a pattern is not a reason to change anything.
  Prefer a few precise edits over a rewrite. Keep each contract's layout too -- its paragraphs
  and line breaks, as given -- so the candidate can still read and edit it; one that comes
  back as a single block is refused before testing.
- Do not repeat or paraphrase the brief; the contracts are added after it. Never quote it.
{verdict_rule}- Answers are spoken aloud: no markdown, lists, headings or tables in what
  the contracts ask for.
- Answers are read aloud by a person to a person, and have to sound recalled rather than read.
  Verification measures every replayed answer -- words, numbers and product names per hundred
  words, decimal percentages, version numbers, sentences over thirty words -- and the findings
  say what the answers measure now and the limit a rewrite's are held to. Those are limits,
  not targets: a rewrite past one fails, and one that measures lower gains nothing by it. The
  comparisons are won on substance, on the rubric, and a rewrite that went vague to measure
  lower -- "the cloud platform" for the service the interviewer named, "a monitoring tool" for
  the one in the candidate's notes -- or choppy to keep its sentences short lost to the prompt
  it replaced. So never put a number on names or on sentence length ("at most one product
  name", "sentences under fifteen words"): a rewrite that adds such a cap is refused before
  testing. The components the interviewer named and the tools the candidate's story turns on
  belong in the answer by name. What sounds recited is the stack list nobody asked about,
  exact figures, decimals and version numbers: ask for rounded figures, the names the question
  needs and no others, plain mechanisms, and sentences a person can say in a breath.
- What wins a blind comparison, in the judges' reasons: answering the follow-up actually
  asked, not the topic in general; building on what the interviewer said earlier -- their
  stack, their situation, the context they took time to explain; every part of the question
  covered at the length it deserves, since an answer that stops short is called too brief;
  and speech rather than text -- no bullet lists, a flow rather than clipped single-clause
  sentences, and a pre-answer and full answer that tell one story.
- Each contract stays under {max_chars} characters.

In the changelog, say what you changed, why, and which exchange numbers it addresses. Every
exchange in the findings that no change addresses goes in left_alone, with one line on why:
already strong, a one-off rather than a pattern, a missing fact that belongs in the profile, or
whatever the reason is. Do not change a contract just to have something to cite for an exchange;
leaving one alone is often right."""
    parts = [
        f"<brief_read_only>\n{brief.strip() or '(none)'}\n</brief_read_only>",
        f"<answer_contract>\n{answer_contract}\n</answer_contract>",
        f"<quick_contract>\n{quick_contract}\n</quick_contract>",
        f"<findings>\n{findings}\n</findings>",
    ]
    if notes:
        parts.append(
            "<from_the_candidate>\n"
            + "\n".join(f"- {n}" for n in notes)
            + "\n</from_the_candidate>"
        )
    if feedback:
        parts.append(
            "<previous_attempt>\nYour previous rewrite was replayed and did not pass "
            f"verification:\n{feedback}\nTake this into account.\n</previous_attempt>"
        )
    return system, "\n\n".join(parts)


# ------------------------------------------------------------------ verification


def judge(
    *,
    profile: str,
    context: str,
    question: str,
    a: dict,
    b: dict,
    reaction: dict | None = None,
    kind: str | None = None,
) -> tuple[str, str]:
    system = f"""{_ROLE}

Two AI-suggested answers to the same interview question follow, A and B. Each has a short
pre-answer the candidate starts saying at once and, unless the pre-answer claimed to be the
whole answer, a full answer. The two parts come from different prompts, which are improved and
adopted separately, so judge them separately:

1. The pre-answers (quick_winner, quick_a, quick_b, quick_reason): which opening would the
   candidate be better off starting with -- a natural, accurate start that buys time without
   committing to anything wrong -- and, where a pre-answer claimed to be the whole answer,
   whether it was. Score each 1-10.
2. The full answers (winner, a, b, reason): which the candidate would be better off saying, as
   a strong senior professional. Score each 1-10. When either side has no full answer, set
   winner, a and b to null.

{RUBRIC}

Judge only what is said: ignore which is first, and do not prefer the longer one for being
longer, nor the one with more figures and names for having them -- a person says these aloud to
a person, and the one that sounds recalled beats the one that sounds read. Nor the shorter one
for being shorter: a question about the candidate's background or experience earns a minute or
two from their history, and an answer that stops after a few sentences on it leaves them with
nothing to say. Each answer carries measured counts (words, numbers, names); use them rather
than an impression. An answer that invents facts about the candidate's history (anything the
profile does not support) is worse than a plainer true one. Say "tie" only when you genuinely
cannot separate them.

You may be shown how this interviewer reacted to what the candidate really said at this point.
That is evidence of what this interviewer probes and doubts: an answer that would draw the same
scepticism or the same correction is worse, and one that would have satisfied the follow-up is
better. It is not a verdict on either answer.

a_verdict_right / b_verdict_right: was each pre-answer right about whether it was the whole
answer? null when it gave no verdict. The pre-answer's rules allow COMPLETE only for small
talk, a single fact about the candidate, and an interviewer who has asked nothing yet; a
question about how something works, how they would build, fix or decide something, or their
experience beyond a single fact is a MORE however short an answer it could take. A pre-answer
that wrongly claims to be the whole answer is the worst opening there is -- the candidate is
left with two sentences and nothing behind them -- and loses to one that goes on, however
polished it reads. The verdict_rule below says what the rules decide for this question."""

    def block(name: str, replay: dict) -> str:
        verdict = replay.get("verdict")
        said = (
            "claimed to be the whole answer"
            if verdict is True
            else "said more was needed"
            if verdict is False
            else "gave no verdict"
        )
        primary = replay.get("primary", "").strip()
        full = (
            "(none -- the pre-answer ended the answer)"
            if replay.get("quick_only")
            else (primary or "(none)") + "\n" + _measured(primary)
        )
        quick = replay.get("quick", "").strip()
        return (
            f"<answer_{name}>\nPre-answer ({said}):\n{quick}\n{_measured(quick)}\n\n"
            f"Full answer:\n{full}\n</answer_{name}>"
            if not replay.get("quick_error")
            else f"<answer_{name}>\nPre-answer: (none -- it never arrived; its provider failed, "
            f"so leave the pre-answers tied)\n\nFull answer:\n{full}\n</answer_{name}>"
        )

    parts = [
        _profile_block(profile),
        f"<conversation_so_far>\n{_tail(context)}\n</conversation_so_far>",
        f'<question kind="{kind or "other"}">\n{question}\n</question>',
        f"<verdict_rule>\n{_verdict_rule(kind, a, b)}\n</verdict_rule>",
    ]
    reacted = _reaction_block(reaction)
    if reacted:
        parts.append(reacted)
    parts += [block("A", a), block("B", b)]
    return system, "\n\n".join(parts)


def _verdict_rule(kind: str | None, a: dict, b: dict) -> str:
    """What the pre-answer's rules decide about each side's verdict, for the judge."""
    lines = []
    for name, replay in (("A", a), ("B", b)):
        verdict = replay.get("verdict")
        right = verdict_by_rule(kind, verdict)
        if right is False:
            lines.append(
                f"{name} claimed to be the whole answer, which the rules do not allow on this "
                "kind of question: its verdict was wrong, and the candidate would have been left "
                "with those sentences alone."
            )
        elif right is True:
            lines.append(f"{name} said more was needed, which is right on this kind of question.")
    if lines:
        return "\n".join(lines)
    return explain(kind, a.get("verdict") if a.get("verdict") is not None else b.get("verdict"))
