"""The coach's transcript: parsing They/You text, grouping exchanges, finding quotes."""

from __future__ import annotations

import pytest

from coach.transcript import (
    TranscriptError,
    candidate_exchanges,
    fill_gaps,
    from_turns,
    locate,
    most_important,
    parse,
    validate_exchanges,
)
from meeting_protocol import SOURCE_MIC, SOURCE_SPEAKER
from transcript import SOURCE_SCREEN

RAW = """\
They: Thanks for joining. Tell me about yourself.
You: I'm a backend engineer.
I've spent eight years on payments.
they (Sarah): Great. How did you scale the ledger?

YOU: We sharded by merchant id and moved writes to an outbox.
They: Interesting, why an outbox?
You: To keep the publish and the write in one transaction.
"""


def test_parse_merges_wrapped_lines_and_is_case_insensitive():
    t = parse(RAW)
    assert [turn.speaker for turn in t.turns] == ["They", "You", "They", "You", "They", "You"]
    assert t.turns[1].text == "I'm a backend engineer. I've spent eight years on payments."
    assert t.text.splitlines()[2] == "They: Great. How did you scale the ledger?"
    # Every offset points at the turn's text in the canonical string.
    for turn in t.turns:
        assert t.text[turn.start : turn.end] == turn.text


def test_parse_merges_consecutive_turns_by_one_speaker():
    t = parse("They: one\nThey: two\nYou: three")
    assert [(x.speaker, x.text) for x in t.turns] == [("They", "one two"), ("You", "three")]


def test_parse_accepts_timestamps():
    t = parse("[00:01] They: hi\n00:02:10 - You: hello")
    assert [x.text for x in t.turns] == ["hi", "hello"]


@pytest.mark.parametrize(
    ("raw", "line"),
    [("Interviewer: hi\nYou: hello", 1), ("They: hi", None), ("", None)],
)
def test_parse_refuses_what_it_cannot_attribute(raw, line):
    with pytest.raises(TranscriptError) as caught:
        parse(raw)
    assert caught.value.line == line


def test_render_stops_at_the_question():
    t = parse(RAW)
    assert t.render(2).endswith("They: Great. How did you scale the ledger?")
    assert "outbox" not in t.render(2)


def test_candidate_exchanges_pair_each_question_with_answer_and_reaction():
    t = parse(RAW)
    assert candidate_exchanges(t) == [
        {"question_turns": [0], "answer_turns": [1], "reaction_turn": 2},
        {"question_turns": [2], "answer_turns": [3], "reaction_turn": 4},
        {"question_turns": [4], "answer_turns": [5], "reaction_turn": None},
    ]


def test_validate_drops_impossible_exchanges_and_fills_the_reaction():
    t = parse(RAW)
    kept = validate_exchanges(
        t,
        [
            {"question_turns": [2], "answer_turns": [3], "reaction_turn": 99, "topic": "ledger"},
            {"question_turns": [1], "answer_turns": [3]},  # a "You" turn as the question
            {"question_turns": [4], "answer_turns": [3]},  # the answer before the question
            {"question_turns": [2], "answer_turns": [5]},  # turn 2 used twice
            {"question_turns": [0], "answer_turns": [1]},
        ],
    )
    assert [(e["idx"], e["question_turns"], e["reaction_turn"]) for e in kept] == [
        (0, [0], 2),
        (1, [2], 4),
    ]
    assert kept[1]["topic"] == "ledger"


def test_locate_finds_quotes_that_differ_in_case_and_punctuation():
    t = parse(RAW)
    start, end = locate(t.text, "we sharded by merchant ID, and moved writes")
    assert t.text[start:end] == "We sharded by merchant id and moved writes"


def test_locate_accepts_a_close_paraphrase_and_refuses_an_invented_one():
    t = parse(RAW)
    found = locate(t.text, "To keep the publish and the write in a single transaction")
    assert (
        found is not None and "To keep the publish and the write in" in t.text[found[0] : found[1]]
    )
    assert locate(t.text, "I led a team of forty engineers at Google") is None


def test_locate_can_be_kept_to_one_span():
    t = parse(RAW)
    answer = t.turns[1]
    assert locate(t.text, "outbox", within=(answer.start, answer.end)) is None


def test_a_recorded_session_becomes_a_transcript_without_its_screen_turns():
    raw = from_turns(
        [
            (SOURCE_SPEAKER, "Tell me about the ledger."),
            (SOURCE_SCREEN, "def ledger():\n    pass"),
            (SOURCE_MIC, "It records every\nmoney movement."),
            (SOURCE_MIC, "  "),
            (SOURCE_MIC, "On Postgres."),
            (SOURCE_SPEAKER, "Why Postgres?"),
        ]
    )
    assert raw == (
        "They: Tell me about the ledger.\n"
        "You: It records every money movement.\n"
        "You: On Postgres.\n"
        "They: Why Postgres?"
    )
    assert [t.text for t in parse(raw).turns] == [
        "Tell me about the ledger.",
        "It records every money movement. On Postgres.",
        "Why Postgres?",
    ]


# ------------------------------------------------------------------ what the model missed

#: From a real interview, shortened: a scenario the interviewer kept adding to.
SCENARIO = "\n".join(
    [
        "They: A public app on Azure is down for users. How would you handle the incident?",
        "You: " + "I would establish the scope and severity, check recent deployments and " * 3,
        "They: no, recent deployment for two months.",
        "You: Are you really making this hard for me, huh?",
        "They: It is peak season between April and September and the heavy load kicks in on "
        "the app, so it is not a change that broke it, it is the consumption.",
        "You: "
        + "Then I would look at scaling limits, the database DTUs and the cache hit rate " * 3,
        "They: Let's say you already restored it. You rolled it back, right?",
        "You: Then I would escalate to the right subject matter experts and keep the bridge open.",
        "They: Who would that be?",
        "You: It could be the app team, the database team or the network people, depending.",
        "They: Thanks, that's all from me.",
        "You: Thank you too.",
    ]
)

#: What a model looking only for questions returned: the first one, follow-ups folded in.
FIRST_PASS = [
    {"question_turns": [0], "answer_turns": [1], "kind": "technical", "question": "Incident?"},
    {"question_turns": [6], "answer_turns": [7, 9], "kind": "technical", "question": "Restored?"},
]


def test_answered_follow_ups_the_model_left_out_are_added():
    t = parse(SCENARIO)
    kept, added = fill_gaps(t, validate_exchanges(t, FIRST_PASS))
    questions = [e["question_turns"] for e in kept]
    # The added facts the candidate had to adjust to, and the probe folded into an answer.
    assert questions == [[0], [4], [6], [8]]
    assert added == 2
    assert kept[1]["answer_turns"] == [5] and "peak season" in kept[1]["question"]
    assert kept[3]["answer_turns"] == [9]
    # Neither a short quip nor a goodbye becomes a question.
    assert all(3 not in e["answer_turns"] and 11 not in e["answer_turns"] for e in kept)


def test_a_clarification_is_not_split_from_the_answer_it_led_to():
    t = parse(
        "\n".join(
            [
                "They: Users across the US have issues logging in. Where do you start?",
                "You: People having problems logging in, in Florida?",
                "They: No, no, the app serves the entire US, from the East Coast to the West "
                "Coast, everyone is logging in from everywhere.",
                "You: " + "Okay, so I would start with the authentication path and sessions " * 3,
            ]
        )
    )
    exchanges = [{"question_turns": [0], "answer_turns": [1, 3], "kind": "technical"}]
    kept, added = fill_gaps(t, validate_exchanges(t, exchanges))
    assert added == 0 and kept[0]["answer_turns"] == [1, 3]


def test_over_the_limit_the_most_important_questions_are_kept_in_order():
    lines = []
    kinds = ["logistics", "technical", "other", "behavioral", "technical"]
    for i, _ in enumerate(kinds):
        lines += [f"They: question {i}?", "You: " + "word " * (10 + i)]
    t = parse("\n".join(lines))
    exchanges = [
        {"question_turns": [2 * i], "answer_turns": [2 * i + 1], "kind": kind}
        for i, kind in enumerate(kinds)
    ]
    kept = most_important(t, exchanges, 3)
    assert [e["kind"] for e in kept] == ["technical", "behavioral", "technical"]
    assert [e["idx"] for e in kept] == [0, 1, 2]
