"""Answer engine: SSE decoding and HTTP error handling. No network, no provider."""

from __future__ import annotations

import json

import httpx
import pytest

from answers import (
    OUTPUT_CONTRACT,
    QUICK_OUTPUT_CONTRACT,
    TRANSCRIPT_OMITTED_MARKER,
    VERDICT_COMPLETE,
    VERDICT_MORE,
    AnswerError,
    OpenAICompatibleAnswerEngine,
    QuickVerdict,
    build_answer_engine,
    build_key_pools,
    build_quick_answer_engine,
    compose_quick_system_prompt,
    compose_system_prompt,
    parse_sse_delta,
    recent_transcript,
    take_quick_verdict,
)
from config import ANSWER_PROVIDERS, ANSWER_QUICK_DEFAULT_MODELS, LlmSettings
from keypool import KeyPool, fingerprint


def settings(**overrides) -> LlmSettings:
    """The answer configuration, which carries no keys unless a test gives it some.

    No environment to clear and no `.env` to exclude: these settings come from the database
    (see ``config.LlmSettings``), so a developer with a real `GROQ_API_KEY` exported cannot
    make these tests reach a provider. That used to take a twenty-name fixture.
    """
    return LlmSettings(**overrides)


def chunk(content: str | None = None, finish: str | None = None) -> str:
    delta = {"content": content} if content is not None else {"role": "assistant"}
    return "data: " + json.dumps(
        {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    )


# ---------------------------------------------------------------- SSE parsing


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        (chunk("hello"), ("hello", None)),
        (chunk("hi", finish="stop"), ("hi", "stop")),
        (chunk(finish="length"), (None, "length")),
        # The role-only opening chunk carries no text.
        (chunk(), (None, None)),
        ("data: [DONE]", (None, "")),
        # SSE event separator, keepalive comment, and fields we do not consume.
        ("", (None, None)),
        ("   ", (None, None)),
        (": keepalive", (None, None)),
        ("event: message", (None, None)),
        ("id: 42", (None, None)),
        # The usage-only final chunk some providers append.
        ('data: {"choices": [], "usage": {"total_tokens": 7}}', (None, None)),
        # Truncated or nonsense payloads must be skipped, never raised: losing one chunk
        # beats losing the answer the candidate is mid-way through reading.
        ('data: {"choices": [{"delta"', (None, None)),
        ("data: not json at all", (None, None)),
        ("data: null", (None, None)),
        ('data: {"choices": "nope"}', (None, None)),
        ('data: {"choices": [null]}', (None, None)),
        # An empty content string is not text.
        (chunk(""), (None, None)),
    ],
)
def test_parse_sse_delta(line, expected):
    assert parse_sse_delta(line) == expected


# ---------------------------------------------------------------- the output contract


def test_the_role_prompt_comes_first_and_the_contract_last():
    """Order is the mechanism: the closing instruction is the one a model weights most."""
    composed = compose_system_prompt("I am a candidate for a networking role.")
    assert composed.startswith("I am a candidate for a networking role.")
    assert composed.endswith(OUTPUT_CONTRACT)


def test_a_role_prompt_demanding_markup_still_gets_the_contract_after_it():
    """A client cannot opt out of being readable; the contract is a guardrail, not advice."""
    composed = compose_system_prompt("Reply as a markdown table with emoji in every cell.")
    assert "markdown table with emoji" in composed
    assert composed.index("markdown table") < composed.index(OUTPUT_CONTRACT)


def test_surrounding_whitespace_in_the_role_prompt_is_tidied():
    composed = compose_system_prompt("\n  be helpful  \n\n")
    assert composed.startswith("be helpful\n\n")


@pytest.mark.parametrize(
    "banned",
    ["markdown", "tables", "emoji", "backticks", "first person"],
)
def test_the_contract_names_what_it_forbids(banned):
    """A vague contract is a contract a model talks itself out of."""
    assert banned in OUTPUT_CONTRACT


@pytest.mark.parametrize("wanted", ["paragraph", "dash", "blank line"])
def test_the_contract_asks_for_layout(wanted):
    """Layout is read with the eye, not pronounced, so it is asked for rather than banned.

    Bulleted lists used to be forbidden here alongside markdown. They are not markup to be
    pronounced: they are how the candidate keeps their place in a 400-word answer while
    talking, so the contract now requests them and only decoration stays banned.
    """
    assert wanted in OUTPUT_CONTRACT


# ---------------------------------------------------------------- the pre-answer contract


def test_the_role_prompt_comes_first_and_the_quick_contract_last():
    composed = compose_quick_system_prompt("I am a candidate for a networking role.")
    assert composed.startswith("I am a candidate for a networking role.")
    assert composed.endswith(QUICK_OUTPUT_CONTRACT)


@pytest.mark.parametrize(
    "banned",
    ["markdown", "tables", "emoji", "backticks", "first person"],
)
def test_the_quick_contract_keeps_the_rules_that_are_about_the_medium(banned):
    """The moment differs between the stages; the medium does not. Both are read aloud."""
    assert banned in QUICK_OUTPUT_CONTRACT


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
    index = QUICK_OUTPUT_CONTRACT.index("cannot tell what is being asked")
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


# ---------------------------------------------------------------- the verdict line


@pytest.mark.parametrize(
    ("prefix", "expected"),
    [
        ("COMPLETE\nI'm in Berlin.", QuickVerdict(True, "I'm in Berlin.")),
        (
            "MORE\nThe thing that drives this is",
            QuickVerdict(False, "The thing that drives this is"),
        ),
        # Tolerant of what a model adds unbidden, and of nothing else.
        ("complete\ntext", QuickVerdict(True, "text")),
        ("COMPLETE.\ntext", QuickVerdict(True, "text")),
        ("**MORE**\ntext", QuickVerdict(False, "text")),
        (" more \ntext", QuickVerdict(False, "text")),
        ("Verdict: COMPLETE\ntext", QuickVerdict(True, "text")),
        # A leading blank line is not the absence of a verdict.
        ("\nMORE\ntext", QuickVerdict(False, "text")),
        # The near miss that must survive untouched: a bridge may legitimately open this way.
        (
            "More than anything, I care about latency.\nand so on",
            QuickVerdict(None, "More than anything, I care about latency.\nand so on"),
        ),
        # No verdict at all: once the first line is longer than one could be, say so.
        (
            "I'd frame this as a question about egress",
            QuickVerdict(None, "I'd frame this as a question about egress"),
        ),
    ],
)
def test_take_quick_verdict(prefix, expected):
    assert take_quick_verdict(prefix) == expected


@pytest.mark.parametrize("prefix", ["", "COMP", "COMPLETE", "MORE", "   MORE"])
def test_the_verdict_is_undecided_until_the_first_line_ends(prefix):
    """Nothing may be emitted while the first line could still turn out to be a verdict.

    At most 16 characters are held, and only for the few milliseconds it takes the next chunk
    to arrive -- the model writes the verdict before anything else.
    """
    assert take_quick_verdict(prefix) is None


@pytest.mark.parametrize(
    ("prefix", "expected"),
    [
        ("COMPLETE", QuickVerdict(True, "")),
        ("MORE", QuickVerdict(False, "")),
        ("COMP", QuickVerdict(None, "COMP")),
        ("", QuickVerdict(None, "")),
    ],
)
def test_a_stream_that_ends_inside_the_first_line_still_decides(prefix, expected):
    """Otherwise a bridge that said only "COMPLETE" would show the word as its text."""
    assert take_quick_verdict(prefix, final=True) == expected


# ---------------------------------------------------------------- the pre-answer's transcript

TRANSCRIPT = "\n".join(
    [
        "They: tell me about the migration",
        "You: we moved 40 services over a weekend",
        "They: and what broke?",
        "You: the write path, mostly",
        "They (still speaking): so how would you do it differently",
    ]
)


def test_a_short_transcript_is_passed_through_untouched():
    assert recent_transcript(TRANSCRIPT, max_chars=10_000) == TRANSCRIPT
    assert TRANSCRIPT_OMITTED_MARKER not in recent_transcript(TRANSCRIPT, max_chars=10_000)


def test_no_budget_means_no_trim():
    assert recent_transcript(TRANSCRIPT, max_chars=0) == TRANSCRIPT
    assert recent_transcript(TRANSCRIPT, max_chars=-1) == TRANSCRIPT


def test_the_tail_is_kept_whole_turns_at_a_time():
    trimmed = recent_transcript(TRANSCRIPT, max_chars=120)
    assert len(trimmed) <= 120
    assert trimmed.startswith(TRANSCRIPT_OMITTED_MARKER)
    # The live question is the whole point of the stage; it can never be the part dropped.
    assert trimmed.endswith("They (still speaking): so how would you do it differently")
    # Whole lines only: no half turn at the top.
    assert "we moved 40 services" not in trimmed
    for line in trimmed.split("\n")[1:]:
        assert line in TRANSCRIPT.split("\n")


def test_the_omission_marker_appears_exactly_once():
    """The client may already have trimmed and marked it; trimming further must not stack."""
    already = f"{TRANSCRIPT_OMITTED_MARKER}\n{TRANSCRIPT}"
    trimmed = recent_transcript(already, max_chars=120)
    assert trimmed.count(TRANSCRIPT_OMITTED_MARKER) == 1
    assert trimmed.startswith(TRANSCRIPT_OMITTED_MARKER)


def test_one_over_long_turn_keeps_its_tail():
    """Consecutive turns are merged into one paragraph, so a single line can exceed the budget.

    Half a question beats none: the end of the line is where the question is.
    """
    long_turn = "They: " + ("blah " * 200) + "so what would you do?"
    trimmed = recent_transcript(long_turn, max_chars=80)
    assert len(trimmed) <= 80
    assert trimmed.endswith("so what would you do?")
    assert trimmed.startswith(TRANSCRIPT_OMITTED_MARKER)


# ---------------------------------------------------------------- the engine


def engine(
    handler, *, pool: KeyPool | None = None, keys=("test-key",), **overrides
) -> OpenAICompatibleAnswerEngine:
    return OpenAICompatibleAnswerEngine(
        keys=pool if pool is not None else KeyPool("testprov", keys),
        base_url="https://example.invalid/v1",
        model="test-model",
        provider="testprov",
        transport=httpx.MockTransport(handler),
        **overrides,
    )


def sse_response(lines: list[str]) -> httpx.Response:
    body = "".join(f"{line}\n\n" for line in lines)
    return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})


async def collect(eng, **kwargs) -> str:
    pieces = [
        piece
        async for piece in eng.stream(
            system_prompt=kwargs.get("system_prompt", "be helpful"),
            transcript=kwargs.get("transcript", "They: hello"),
        )
    ]
    return "".join(pieces)


async def test_streams_text_in_order():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        seen["auth"] = request.headers["authorization"]
        seen["url"] = str(request.url)
        return sse_response(
            [chunk("Sure"), chunk(", I would"), chunk(" start there."), "data: [DONE]"]
        )

    eng = engine(handler)
    assert await collect(eng) == "Sure, I would start there."
    await eng.shutdown()

    assert seen["url"] == "https://example.invalid/v1/chat/completions"
    assert seen["auth"] == "Bearer test-key"
    body = seen["body"]
    assert body["model"] == "test-model"
    assert body["stream"] is True
    # No cap configured, so neither spelling goes out and the model's own ceiling applies.
    assert "max_completion_tokens" not in body and "max_tokens" not in body
    assert body["messages"][0] == {"role": "system", "content": "be helpful"}
    assert "They: hello" in body["messages"][1]["content"]


async def test_stops_at_finish_reason_without_done():
    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response([chunk("done"), chunk(finish="stop"), chunk(" extra")])

    eng = engine(handler)
    assert await collect(eng) == "done"
    await eng.shutdown()


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (401, "answer_auth"),
        (403, "answer_auth"),
        (429, "answer_rate_limited"),
        (400, "answer_bad_request"),
        (404, "answer_bad_request"),
        (503, "answer_upstream"),
    ],
)
async def test_http_errors_map_to_codes(status, code):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"error": {"message": "nope"}})

    eng = engine(handler, retries=0)
    with pytest.raises(AnswerError) as excinfo:
        await collect(eng)
    assert excinfo.value.code == code
    await eng.shutdown()


async def test_a_dead_model_id_names_the_setting():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": {"message": "model_not_found"}})

    eng = engine(handler, retries=0)
    with pytest.raises(AnswerError, match="answer_model"):
        await collect(eng)
    await eng.shutdown()


async def test_each_stage_names_its_own_model_setting():
    """Two stages, two variables. Naming the wrong one sends the operator to the wrong line."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": {"message": "model_not_found"}})

    eng = engine(handler, retries=0, model_setting="answer_quick_model")
    with pytest.raises(AnswerError, match="answer_quick_model"):
        await collect(eng)
    await eng.shutdown()


async def test_rate_limit_reports_retry_after():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json={}, headers={"Retry-After": "12"})

    eng = engine(handler, retries=0)
    with pytest.raises(AnswerError, match="retry in 12s"):
        await collect(eng)
    await eng.shutdown()


async def test_retries_once_before_any_token():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(500, json={})
        return sse_response([chunk("second try"), "data: [DONE]"])

    eng = engine(handler, retries=1)
    assert await collect(eng) == "second try"
    assert calls["n"] == 2
    await eng.shutdown()


async def test_gives_up_after_the_retry_budget():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(500, json={})

    eng = engine(handler, retries=1)
    with pytest.raises(AnswerError):
        await collect(eng)
    assert calls["n"] == 2
    await eng.shutdown()


async def test_does_not_retry_once_text_has_been_shown():
    """A silent retry mid-answer would rewrite text the candidate is already reading."""
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            # Valid text, then a transport failure part-way through the stream.
            return httpx.Response(
                200,
                stream=_failing_stream(f"{chunk('partial')}\n\n"),
                headers={"content-type": "text/event-stream"},
            )
        return sse_response([chunk("retried"), "data: [DONE]"])

    eng = engine(handler, retries=1)
    with pytest.raises(AnswerError):
        await collect(eng)
    assert calls["n"] == 1
    await eng.shutdown()


def _failing_stream(prefix: str):
    class Failing(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield prefix.encode()
            raise httpx.ReadError("connection dropped")

    return Failing()


async def test_transport_errors_become_answer_errors():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("no route to host")

    eng = engine(handler, retries=0)
    with pytest.raises(AnswerError) as excinfo:
        await collect(eng)
    assert excinfo.value.code == "answer_timeout"
    await eng.shutdown()


# ---------------------------------------------------------------- key rotation


def keys_used(requests: list[httpx.Request]) -> list[str]:
    return [r.headers["authorization"].removeprefix("Bearer ") for r in requests]


async def test_consecutive_asks_rotate_over_the_keys():
    """Rotation is preventative: spreading asks is what keeps a per-key limit at a distance."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return sse_response([chunk("ok"), "data: [DONE]"])

    eng = engine(handler, keys=("k1", "k2"))
    for _ in range(3):
        assert await collect(eng) == "ok"
    await eng.shutdown()
    assert keys_used(seen) == ["k1", "k2", "k1"]


async def test_a_rate_limited_key_fails_over_inside_one_ask():
    """The failure this whole feature exists for: one key is spent, the ask still succeeds."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if len(seen) == 1:
            return httpx.Response(429, json={}, headers={"Retry-After": "30"})
        return sse_response([chunk("answered anyway"), "data: [DONE]"])

    p = KeyPool("testprov", ("k1", "k2"))
    eng = engine(handler, pool=p, retries=0)
    assert await collect(eng) == "answered anyway"
    await eng.shutdown()

    assert keys_used(seen) == ["k1", "k2"]
    health = {h.fingerprint: h for h in p.health()}
    limited = health[fingerprint("k1")]
    assert limited.state == "rate_limited"
    # The provider's own Retry-After, not the configured default.
    assert limited.cooling_for_s is not None and 25 <= limited.cooling_for_s <= 30
    assert health[fingerprint("k2")].state == "ok"


async def test_failover_does_not_spend_the_retry_budget():
    """`retries=0` is the pre-answer's setting, and failover has to work there."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if len(seen) < 3:
            return httpx.Response(401, json={"error": {"message": "invalid api key"}})
        return sse_response([chunk("third key"), "data: [DONE]"])

    eng = engine(handler, keys=("k1", "k2", "k3"), retries=0, key_attempts=3)
    assert await collect(eng) == "third key"
    await eng.shutdown()
    assert keys_used(seen) == ["k1", "k2", "k3"]


async def test_key_attempts_bounds_the_failover():
    """The pre-answer's two seconds cannot afford an unbounded walk over a long key list."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(429, json={})

    eng = engine(handler, keys=("k1", "k2", "k3", "k4"), retries=0, key_attempts=2)
    with pytest.raises(AnswerError) as excinfo:
        await collect(eng)
    await eng.shutdown()
    assert len(seen) == 2
    # And the error says rotation was tried, so nobody goes looking for one bad key.
    assert excinfo.value.code == "answer_rate_limited"
    assert "tried 2 of 4 testprov keys" in str(excinfo.value)


async def test_one_key_attempt_disables_failover_but_not_rotation():
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(429, json={})

    eng = engine(handler, keys=("k1", "k2"), retries=0, key_attempts=1)
    with pytest.raises(AnswerError):
        await collect(eng)
    with pytest.raises(AnswerError):
        await collect(eng)
    await eng.shutdown()
    # One request per ask, and the second ask started on the other key.
    assert keys_used(seen) == ["k1", "k2"]


async def test_a_bad_model_does_not_burn_the_keys():
    """Every key would fail identically, so cooling one throws away a working key for nothing."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(404, json={"error": {"message": "model_not_found"}})

    p = KeyPool("testprov", ("k1", "k2"))
    eng = engine(handler, pool=p, retries=0)
    with pytest.raises(AnswerError, match="answer_model"):
        await collect(eng)
    await eng.shutdown()
    assert len(seen) == 1
    assert p.counts() == {"ok": 2, "cooling": 0}


async def test_a_spent_account_is_told_apart_from_a_rate_limit():
    """Billing exhaustion arrives as a 429 in this dialect, and it does not lift in 20 seconds."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(429, json={"error": {"code": "insufficient_quota"}})

    p = KeyPool("testprov", ("k1",))
    eng = engine(handler, pool=p, retries=0)
    with pytest.raises(AnswerError) as excinfo:
        await collect(eng)
    await eng.shutdown()
    assert excinfo.value.code == "answer_quota"
    assert p.health()[0].state == "exhausted"


async def test_both_stages_share_one_providers_pool():
    """A limit the bridge ran into is one the answer proper must not walk straight back into."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if len(seen) == 1:
            return httpx.Response(429, json={})
        return sse_response([chunk("ok"), "data: [DONE]"])

    cfg = settings(
        answer_provider="groq",
        answer_quick_provider="groq",
        groq_api_keys=["k1", "k2"],
        answer_quick_retries=0,
    )
    pools = build_key_pools(cfg)
    transport = httpx.MockTransport(handler)
    quick = build_quick_answer_engine(cfg, pools=pools, transport=transport)
    primary = build_answer_engine(cfg, pools=pools, transport=transport)
    assert quick is not None and primary is not None

    # The bridge burns k1 and succeeds on k2 ...
    assert await collect(quick) == "ok"
    # ... and the answer proper does not go back to k1.
    assert await collect(primary) == "ok"
    await quick.shutdown()
    await primary.shutdown()
    assert keys_used(seen) == ["k1", "k2", "k2"]


def test_pools_are_reused_when_a_providers_keys_are_unchanged():
    """So editing an unrelated setting cannot wipe the cooldowns and undo the rotation."""
    cfg = settings(answer_provider="groq", groq_api_keys=["k1", "k2"])
    first = build_key_pools(cfg)
    again = build_key_pools(cfg, previous=first)
    assert again["groq"] is first["groq"]

    changed = build_key_pools(
        settings(answer_provider="groq", groq_api_keys=["k1", "k2", "k3"]), previous=first
    )
    assert changed["groq"] is not first["groq"]
    assert changed["groq"].keys == ("k1", "k2", "k3")


def test_a_pool_is_built_for_every_provider_with_keys():
    pools = build_key_pools(settings(groq_api_keys=["a"], gemini_api_keys=["b", "c"]))
    assert set(pools) == {"groq", "gemini"}
    assert len(pools["gemini"]) == 2


# ---------------------------------------------------------------- reasoning models


async def test_reasoning_effort_is_sent_when_configured():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return sse_response([chunk("ok"), "data: [DONE]"])

    eng = engine(handler, reasoning_effort="low")
    await collect(eng)
    await eng.shutdown()
    assert seen["body"]["reasoning_effort"] == "low"


async def test_reasoning_effort_is_omitted_when_blank():
    """A model that does not reason rejects the parameter outright."""
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return sse_response([chunk("ok"), "data: [DONE]"])

    eng = engine(handler, reasoning_effort="")
    await collect(eng)
    await eng.shutdown()
    assert "reasoning_effort" not in seen["body"]


async def test_max_tokens_is_sent_when_configured():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return sse_response([chunk("ok"), "data: [DONE]"])

    eng = engine(handler, max_tokens=6000)
    await collect(eng)
    await eng.shutdown()
    # The deprecated `max_tokens` spelling is rejected by newer OpenAI-compatible APIs.
    assert seen["body"]["max_completion_tokens"] == 6000
    assert "max_tokens" not in seen["body"]


async def test_a_model_rejecting_reasoning_effort_is_retried_without_it():
    """Measured against Groq: allam-2-7b 400s on the parameter. Shed it, do not fail."""
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if "reasoning_effort" in body:
            return httpx.Response(
                400,
                json={"error": {"message": "`reasoning_effort` is not supported with this model"}},
            )
        return sse_response([chunk("second try"), "data: [DONE]"])

    eng = engine(handler, reasoning_effort="low", retries=0)
    assert await collect(eng) == "second try"
    await eng.shutdown()
    assert len(bodies) == 2
    assert "reasoning_effort" in bodies[0] and "reasoning_effort" not in bodies[1]


async def test_an_unrelated_400_is_not_retried():
    """The shed-and-retry is narrow: a 4xx about anything else still fails immediately."""
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(400, json={"error": {"message": "model_not_found"}})

    eng = engine(handler, reasoning_effort="low", retries=0)
    with pytest.raises(AnswerError):
        await collect(eng)
    await eng.shutdown()
    assert calls["n"] == 1


async def test_the_finish_reason_is_reported_to_the_caller():
    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response([chunk("cut off here"), chunk(finish="length")])

    eng = engine(handler)
    outcome: dict = {}
    pieces = [
        piece async for piece in eng.stream(system_prompt="p", transcript="t", outcome=outcome)
    ]
    await eng.shutdown()
    assert "".join(pieces) == "cut off here"
    assert outcome["finish_reason"] == "length"


async def test_the_done_sentinel_is_not_a_finish_reason():
    """`data: [DONE]` says the stream ended, not why, so it must not masquerade as one."""

    def handler(request: httpx.Request) -> httpx.Response:
        return sse_response([chunk("all good"), "data: [DONE]"])

    eng = engine(handler)
    outcome: dict = {}
    async for _ in eng.stream(system_prompt="p", transcript="t", outcome=outcome):
        pass
    await eng.shutdown()
    assert "finish_reason" not in outcome


# ---------------------------------------------------------------- the factory


def test_build_returns_none_when_off():
    assert build_answer_engine(settings(answer_provider="off")) is None


def test_build_returns_none_without_a_key():
    assert build_answer_engine(settings(answer_provider="groq", groq_api_keys=[])) is None


def test_build_uses_the_provider_default_model():
    eng = build_answer_engine(settings(answer_provider="groq", groq_api_keys=["k"]))
    assert eng is not None
    assert eng.model == "openai/gpt-oss-120b"
    assert eng.description == "groq:openai/gpt-oss-120b"


def test_build_honours_an_explicit_model():
    eng = build_answer_engine(
        settings(answer_provider="openrouter", openrouter_api_keys=["k"], answer_model="x/y")
    )
    assert eng is not None
    assert eng.model == "x/y"


def test_provider_config_blanks_when_off():
    assert settings(answer_provider="off").answer_provider_config() == ("", (), "")


def test_answers_enabled_needs_both_a_provider_and_a_key():
    assert not settings(answer_provider="off", groq_api_keys=["k"]).answers_enabled()
    assert not settings(answer_provider="groq").answers_enabled()
    assert settings(answer_provider="gemini", gemini_api_keys=["k"]).answers_enabled()


# ---------------------------------------------------------------- the pre-answer factory


def test_build_quick_returns_none_when_off():
    assert build_quick_answer_engine(settings(answer_quick_provider="off")) is None


def test_build_quick_returns_none_without_a_key():
    assert build_quick_answer_engine(settings(answer_quick_provider="groq")) is None


def test_build_quick_prefers_the_fast_default_model():
    """Not ANSWER_PROVIDERS' default, which on groq is the 120b: far too slow for 2 seconds."""
    eng = build_quick_answer_engine(settings(answer_quick_provider="groq", groq_api_keys=["k"]))
    assert eng is not None
    assert eng.model == ANSWER_QUICK_DEFAULT_MODELS["groq"]
    assert eng.model != ANSWER_PROVIDERS["groq"][1]


def test_build_quick_honours_an_explicit_model():
    eng = build_quick_answer_engine(
        settings(answer_quick_provider="groq", groq_api_keys=["k"], answer_quick_model="x/y")
    )
    assert eng is not None
    assert eng.model == "x/y"


def test_build_quick_falls_back_to_the_provider_default():
    """Only groq overrides a default, so the other two resolve through ANSWER_PROVIDERS."""
    eng = build_quick_answer_engine(settings(answer_quick_provider="gemini", gemini_api_keys=["k"]))
    assert eng is not None
    assert eng.model == "gemini-2.0-flash"


def test_both_stages_resolve_through_one_provider_table():
    cfg = settings(answer_quick_provider="gemini", gemini_api_keys=["k"])
    base_url, api_keys, _ = cfg.answer_quick_provider_config()
    assert base_url == ANSWER_PROVIDERS["gemini"][0]
    assert api_keys == ("k",)
    overridden = settings(
        answer_quick_provider="gemini",
        gemini_api_keys=["k"],
        answer_quick_base_url="https://proxy.invalid/v1",
    )
    assert overridden.answer_quick_provider_config()[0] == "https://proxy.invalid/v1"


def test_the_two_stages_do_not_read_each_others_settings():
    """The whole point of the stage: a slow primary and a fast bridge, configured apart."""
    cfg = settings(
        answer_provider="gemini",
        gemini_api_keys=["k"],
        answer_model="gemini-3.5-flash-lite",
        answer_quick_provider="groq",
        groq_api_keys=["k2"],
    )
    primary = build_answer_engine(cfg)
    quick = build_quick_answer_engine(cfg)
    assert primary is not None and quick is not None
    assert primary.description == "gemini:gemini-3.5-flash-lite"
    assert quick.description == f"groq:{ANSWER_QUICK_DEFAULT_MODELS['groq']}"


def test_quick_answers_enabled_needs_both_a_provider_and_a_key():
    assert not settings(answer_quick_provider="off", groq_api_keys=["k"]).quick_answers_enabled()
    assert not settings(answer_quick_provider="groq").quick_answers_enabled()
    assert settings(answer_quick_provider="groq", groq_api_keys=["k"]).quick_answers_enabled()


async def test_the_quick_token_cap_reaches_the_request_body():
    """The env var this stage was asked for: MS_ANSWER_QUICK_MAX_TOKENS, on the wire."""
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return sse_response([chunk("ok"), "data: [DONE]"])

    eng = build_quick_answer_engine(
        settings(answer_quick_provider="groq", groq_api_keys=["k"], answer_quick_max_tokens=192),
        transport=httpx.MockTransport(handler),
    )
    assert eng is not None
    await collect(eng)
    await eng.shutdown()
    assert seen["body"]["max_completion_tokens"] == 192
    assert "max_tokens" not in seen["body"]


async def test_the_quick_stage_caps_its_models_thinking_by_default():
    """The default model reasons, and unbounded it spends the bridge's budget doing it.

    Measured on gpt-oss-20b: `low` gave 298 characters and `finish: stop` in 0.26s, while
    leaving the parameter off had the same model cut off mid-sentence at the cap.
    """
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return sse_response([chunk("ok"), "data: [DONE]"])

    eng = build_quick_answer_engine(
        settings(answer_quick_provider="groq", groq_api_keys=["k"]),
        transport=httpx.MockTransport(handler),
    )
    assert eng is not None
    await collect(eng)
    await eng.shutdown()
    assert seen["body"]["reasoning_effort"] == "low"


async def test_a_blank_quick_reasoning_effort_drops_the_parameter():
    """For a model that rejects it outright, set explicitly rather than left to shed-and-retry:
    that retry happens before the retry budget is consulted, so it costs a round trip per ask."""
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return sse_response([chunk("ok"), "data: [DONE]"])

    eng = build_quick_answer_engine(
        settings(
            answer_quick_provider="groq", groq_api_keys=["k"], answer_quick_reasoning_effort=""
        ),
        transport=httpx.MockTransport(handler),
    )
    assert eng is not None
    await collect(eng)
    await eng.shutdown()
    assert "reasoning_effort" not in seen["body"]
