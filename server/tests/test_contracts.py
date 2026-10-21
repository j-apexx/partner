"""The default output contracts: what the text has to say, and still say after an edit.

These are the *defaults* for `answer_output_contract` and `answer_quick_output_contract` (see
``contracts.py``) -- the two prompts a server with no stored row answers on. An operator can
replace either one, and nothing here constrains what they put there; what it constrains is the
text this repository ships, which is the one version every measurement in ``contracts.py`` and
``config.py`` was taken against.

So these read as assertions about prose, which is unusual and deliberate. Each one is a
decision that was arrived at by measuring a model's behaviour and that a later edit would
silently undo: a contract is not type-checked, and a dropped requirement costs a worse answer
in somebody's interview rather than a failing import.

The one hard coupling to code is the verdict line, which ``answers.take_quick_verdict`` parses
out of what the model writes. That is pinned here, from both ends.
"""

from __future__ import annotations

import pytest

from answers import VERDICT_COMPLETE, VERDICT_MORE, QuickVerdict, take_quick_verdict
from contracts import (
    ANSWER_BRIEF,
    OUTPUT_CONTRACT,
    QUICK_NOTE,
    QUICK_OUTPUT_CONTRACT,
    QUICK_SCREEN_NOTE,
    SCREEN_ANSWER_OUTPUT_CONTRACT,
    quick_note,
)

# ---------------------------------------------------------------- the answer proper


@pytest.mark.parametrize(
    "named",
    ["markdown", "tables", "emoji", "backticks", "headings", "first person"],
)
def test_the_contract_names_its_formatting_rules(named):
    """A vague contract is a contract a model talks itself out of."""
    assert named in OUTPUT_CONTRACT


def test_the_full_answer_writes_code_when_code_is_asked_for():
    """Asked to implement, it used to describe the code in prose -- the contract banned
    backticks outright, so there was nowhere to put it. The session page renders markdown, so
    code now comes as a fenced block, and only when code was asked for."""
    assert "fenced markdown block tagged with its language" in OUTPUT_CONTRACT
    assert "only when code is asked for" in OUTPUT_CONTRACT
    assert "no headings, no tables, no emoji" in OUTPUT_CONTRACT


@pytest.mark.parametrize("contract", [OUTPUT_CONTRACT, QUICK_OUTPUT_CONTRACT])
def test_neither_stage_answers_with_a_question(contract):
    """The client's default role prompt used to ask for a clarifying question back whenever a
    question was cut off -- which at ask time it usually is. Both stages now say otherwise, and
    say which question to answer instead."""
    lowered = contract.lower()
    assert "never answer with a question" in lowered or "never ask anything" in lowered
    assert "most likely reading" in lowered
    assert "which question" in lowered


def test_only_the_full_answer_may_end_with_a_clarifying_question():
    """After a full answer, one short question checks the reading was right. The pre-answer is
    read aloud first, so a question there would hand the floor back before the answer lands."""
    assert "very last line, after the full answer" in OUTPUT_CONTRACT
    assert "never more than one" in OUTPUT_CONTRACT.lower()
    assert "clarifying question i can ask" not in QUICK_OUTPUT_CONTRACT.lower()


@pytest.mark.parametrize("contract", [OUTPUT_CONTRACT, QUICK_OUTPUT_CONTRACT])
def test_both_stages_speak_as_the_candidate(contract):
    """A transcript full of the interviewer's "we" and "our" pulls a model into their voice."""
    assert "never as the interviewer" in contract


@pytest.mark.parametrize("wanted", ["paragraph", "dash", "blank line"])
def test_the_contract_asks_for_layout(wanted):
    """Layout is read with the eye, not pronounced, so it is asked for rather than banned.

    Bulleted lists used to be forbidden here alongside markdown. They are not markup to be
    pronounced: they are how the candidate keeps their place in a 400-word answer while
    talking, so the contract now requests them and only decoration stays banned.
    """
    assert wanted in OUTPUT_CONTRACT


# ---------------------------------------------------------------- the pre-answer


@pytest.mark.parametrize(
    "banned",
    ["markdown", "tables", "emoji", "backticks", "first person"],
)
def test_the_quick_contract_keeps_the_rules_that_are_about_the_medium(banned):
    """The moment differs between the stages; the medium does not. Both are read aloud."""
    assert banned in QUICK_OUTPUT_CONTRACT


def test_the_quick_contract_never_asks_the_interviewer_anything():
    """The pre-answer fills the gap before the full answer and is spoken as its first words, so
    it is always a statement -- even for a question that was cut off."""
    assert "Never ask anything" in QUICK_OUTPUT_CONTRACT
    assert "make sure I have the question right" not in QUICK_OUTPUT_CONTRACT
    assert "most likely reading" in QUICK_OUTPUT_CONTRACT


def test_the_quick_contract_asks_for_an_opening_rather_than_an_answer():
    """The guard against the two contracts drifting into each other.

    Note it is not a length comparison: this contract is the *longer* text, because asking a
    model for less than it wants to give takes more words than asking for more.
    """
    assert "Two or three sentences" in QUICK_OUTPUT_CONTRACT
    assert "Do not try to be complete" in QUICK_OUTPUT_CONTRACT
    # The primary's demands for depth are exactly what must not leak in here.
    assert "Give the whole answer" not in QUICK_OUTPUT_CONTRACT
    assert "keep going" not in QUICK_OUTPUT_CONTRACT
    # And the inverse, so the pair cannot converge from the other side either.
    assert "Two or three sentences" not in OUTPUT_CONTRACT


def test_the_quick_contract_covers_both_a_bridge_and_a_whole_answer():
    """Two modes, because some turns need no fuller answer at all."""
    assert "After MORE" in QUICK_OUTPUT_CONTRACT
    assert "After COMPLETE" in QUICK_OUTPUT_CONTRACT
    # The COMPLETE mode must not inherit the bridge's "do not finish the thought".
    assert "the whole of it" in QUICK_OUTPUT_CONTRACT


def test_the_quick_contract_sets_a_high_bar_for_claiming_completeness():
    """The asymmetry is in the prompt because it is the whole argument.

    A hard question wrongly called COMPLETE leaves the candidate holding two sentences with
    nothing behind them; a redundant full answer costs some screen.
    """
    assert "MORE is the default" in QUICK_OUTPUT_CONTRACT
    assert "when in doubt write MORE" in QUICK_OUTPUT_CONTRACT
    # A technical question is a MORE however simple it looks -- "what is BGP used for" must not
    # end an ask just because two sentences could cover it.
    assert "however simple it looks" in QUICK_OUTPUT_CONTRACT
    # But the turns that *are* COMPLETE are named rather than left to judgement. Measured:
    # with only the bias and no list, gpt-oss-20b called "hi, how are you" and "what is your
    # notice period" MORE and answered each one twice.
    assert "always COMPLETE" in QUICK_OUTPUT_CONTRACT
    for named in ("greeting", "notice period", "where I am based"):
        assert named in QUICK_OUTPUT_CONTRACT


def test_the_quick_contract_asks_for_both_cadences():
    """A bridge has to sound unfinished, and a whole answer has to sound finished.

    And unfinished is not unsure: hedging buys the same "more is coming" signal at the price
    of sounding like someone who does not know, which in an interview costs more.
    """
    assert "Land it unfinished" in QUICK_OUTPUT_CONTRACT
    assert "Land this one finished" in QUICK_OUTPUT_CONTRACT
    assert "Unfinished is not unsure" in QUICK_OUTPUT_CONTRACT
    assert "No hedging" in QUICK_OUTPUT_CONTRACT


def test_a_cut_off_question_asks_for_more_rather_than_claiming_completeness():
    """You cannot have finished answering a question you could not read."""
    index = QUICK_OUTPUT_CONTRACT.index("cannot tell exactly what is being asked")
    assert VERDICT_MORE in QUICK_OUTPUT_CONTRACT[index : index + 120]


def test_the_quick_contract_asks_for_the_verdict_the_parser_reads():
    """The prompt and the parser cannot be allowed to drift: the parse would silently stop."""
    for verdict in (VERDICT_COMPLETE, VERDICT_MORE):
        assert verdict in QUICK_OUTPUT_CONTRACT
    assert take_quick_verdict(f"{VERDICT_COMPLETE}\ntext") == QuickVerdict(True, "text")
    assert take_quick_verdict(f"{VERDICT_MORE}\ntext") == QuickVerdict(False, "text")


def test_the_quick_contract_forbids_promising_what_comes_next():
    """Whatever this stage says has been spoken by the time the full answer exists.

    So a bridge that announces "there are three options" commits the candidate to a shape the
    answer behind it never agreed to. Named in a test because it is the requirement a future
    edit is most likely to drop.
    """
    assert "no promise about what comes next" in QUICK_OUTPUT_CONTRACT


@pytest.mark.parametrize("contract", [OUTPUT_CONTRACT, QUICK_OUTPUT_CONTRACT])
def test_both_stages_answer_a_typed_question(contract):
    """The session window sends what the candidate typed in place of "What should I say?"."""
    assert "What should I say?" in contract
    from answers import TYPED_QUESTION_LABEL

    assert TYPED_QUESTION_LABEL in contract.replace("\n", " ")


# ---------------------------------------------------------------- where facts come from


def test_the_brief_keeps_my_history_to_my_notes():
    """A real interview's answers invented a migration, a tool and a metric the resume never
    mentioned, because the brief asked for specifics without saying where they may come from."""
    assert "My own history comes only from my notes" in ANSWER_BRIEF
    assert "Never invent a metric, a tool, an incident or a project" in ANSWER_BRIEF


def test_the_brief_wants_numbers_that_add_up_and_names_that_exist():
    assert "Numbers have to add up" in ANSWER_BRIEF
    assert "only when you are sure it exists" in ANSWER_BRIEF


def test_the_brief_says_the_captions_mishear():
    assert "mishears words" in ANSWER_BRIEF


def test_the_full_answer_keeps_experience_answers_to_about_a_minute():
    assert "about a minute of speaking" in OUTPUT_CONTRACT
    assert "keep going" not in OUTPUT_CONTRACT


def test_every_pre_answer_is_reminded_not_to_commit_to_numbers_or_names():
    assert quick_note(screen_coming=False) == QUICK_NOTE
    assert "no numbers" in QUICK_NOTE
    with_screen = quick_note(screen_coming=True)
    assert with_screen.startswith(QUICK_NOTE)
    assert with_screen.endswith(QUICK_SCREEN_NOTE)


# ---------------------------------------------------------------- the screen answer


#: The screen-answer rules with their line breaks folded, so a phrase can be looked for
#: wherever the text happens to wrap.
SCREEN_RULES = " ".join(SCREEN_ANSWER_OUTPUT_CONTRACT.split())


def test_the_screen_answer_is_four_to_six_spoken_sentences():
    """Adapted from the pre-answer's rules, but it is the whole answer, so longer than its
    two or three sentences."""
    assert "Four to six sentences" in SCREEN_RULES
    assert "Two or three sentences" not in SCREEN_RULES
    assert "Give the whole answer" not in SCREEN_RULES


def test_the_screen_answer_has_no_verdict_and_uses_the_screen():
    """Nothing parses a verdict on this stage, and unlike the pre-answer it is given the
    screen reading."""
    assert VERDICT_COMPLETE not in SCREEN_RULES
    assert VERDICT_MORE not in SCREEN_RULES
    assert "You cannot see my screen" not in SCREEN_RULES
    assert "What is on my screen right now:" in SCREEN_RULES


def test_the_screen_answer_writes_code_when_code_is_asked_for():
    assert "fenced markdown block tagged with its language" in SCREEN_RULES
    assert "only when code is asked for" in SCREEN_RULES


def test_the_screen_answer_keeps_the_pre_answers_rules_about_the_medium():
    for wanted in [
        "Never ask anything",
        "most likely reading",
        "never as the interviewer",
        "What should I say?",
        "first person",
        "no backticks",
    ]:
        assert wanted in SCREEN_RULES


# ---------------------------------------------------------------- from the interview review


def test_the_full_answer_shapes_itself_to_the_kind_of_question():
    """One shape for every question fitted none of a real interview's: see contracts.py."""
    for kind in [
        "Tell me about yourself",
        "yes or no as the first word",
        "A challenge to my background",
        "the mechanics, not the benefits",
        "Whether I have used something in practice",
    ]:
        assert kind in OUTPUT_CONTRACT


@pytest.mark.parametrize("contract", [OUTPUT_CONTRACT, QUICK_OUTPUT_CONTRACT])
def test_a_new_question_replaces_the_one_before_it(contract):
    """The pre-answer twice answered the previous question after a new one was asked."""
    assert "the new question is the open" in " ".join(contract.split())


def test_a_turn_with_no_question_gets_a_short_reply():
    assert "do not answer a question\nnobody has asked yet" in OUTPUT_CONTRACT
    assert "has asked nothing yet" in QUICK_OUTPUT_CONTRACT


def test_the_brief_keeps_the_job_description_out_of_my_mouth():
    assert "never as a script" in ANSWER_BRIEF
    assert '"since" the year my notes give' in " ".join(ANSWER_BRIEF.split())


def test_the_rules_name_no_particular_interview():
    """The rules serve every interview and every profile; what is particular to one belongs in
    its profile notes."""
    for name in [
        "Octopus",
        "Datadog",
        "Azure",
        "LinkedIn",
        "2022",
        "contractor",
        "Aviatrix",
        "VDI",
    ]:
        for text in (ANSWER_BRIEF, OUTPUT_CONTRACT, QUICK_OUTPUT_CONTRACT):
            assert name not in text


def test_every_part_of_a_question_is_answered_and_their_situation_noticed():
    rules = " ".join(OUTPUT_CONTRACT.split())
    assert "every part answered, in the order it was asked" in rules
    assert "their own situation" in rules


def test_my_role_keeps_the_level_my_notes_give_it():
    assert "My role keeps the level my notes give it" in " ".join(ANSWER_BRIEF.split())


def test_the_full_answer_reads_aloud_from_a_glance():
    rules = " ".join(OUTPUT_CONTRACT.split())
    assert "no more than one or two product names" in rules
    assert "no bold labels" in rules


def test_the_screen_answer_takes_several_screenshots_as_one():
    assert "several screenshots I took one after another" in SCREEN_RULES
    assert "not only the last screenshot" in SCREEN_RULES
    assert "one block per file" in SCREEN_RULES
