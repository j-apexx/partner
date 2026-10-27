"""Answer engine: SSE decoding and HTTP error handling. No network, no provider."""

from __future__ import annotations

import json

import httpx
import pytest

from answers import (
    ASK_SUFFIX,
    SCREEN_LABEL,
    TRANSCRIPT_OMITTED_MARKER,
    TRANSCRIPT_PREAMBLE,
    TYPED_QUESTION_LABEL,
    AnswerError,
    OpenAICompatibleAnswerEngine,
    QuickVerdict,
    build_answer_engine,
    build_key_pools,
    build_quick_answer_engine,
    build_screen_engine,
    compose_system_prompt,
    parse_sse_delta,
    recent_transcript,
    screen_text,
    screen_user_content,
    take_quick_verdict,
    user_turn,
)
from config import (
    ANSWER_PROVIDERS,
    ANSWER_QUICK_DEFAULT_MODELS,
    SCREEN_DEFAULT_MODELS,
    LlmSettings,
)
from contracts import (
    ANSWER_BRIEF,
    NOTES_HEADING,
    OUTPUT_CONTRACT,
    QUICK_OUTPUT_CONTRACT,
    SCREEN_CONTEXT_LABEL,
    SCREEN_PROMPT,
)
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


# ---------------------------------------------------------------- composing a system prompt


def test_the_role_prompt_comes_first_and_the_contract_last():
    """Order is the mechanism: the closing instruction is the one a model weights most."""
    composed = compose_system_prompt(
        "I am a candidate for a networking role.", OUTPUT_CONTRACT, brief=""
    )
    assert composed.startswith("I am a candidate for a networking role.")
    assert composed.endswith(OUTPUT_CONTRACT)


def test_a_role_prompt_demanding_markup_still_gets_the_contract_after_it():
    """A client cannot opt out of being readable; the contract is a guardrail, not advice."""
    composed = compose_system_prompt(
        "Reply as a markdown table with emoji in every cell.", OUTPUT_CONTRACT, brief=ANSWER_BRIEF
    )
    assert "markdown table with emoji" in composed
    assert composed.index("markdown table") < composed.index(OUTPUT_CONTRACT)


def test_surrounding_whitespace_in_the_role_prompt_is_tidied():
    composed = compose_system_prompt("\n  be helpful  \n\n", OUTPUT_CONTRACT, brief="")
    assert composed.startswith("be helpful\n\n")


@pytest.mark.parametrize("contract", [OUTPUT_CONTRACT, QUICK_OUTPUT_CONTRACT])
def test_both_stages_compose_the_same_way(contract):
    """One function, two settings: the stages differ in contract and in nothing else here."""
    assert compose_system_prompt("who I am", contract, brief="") == f"who I am\n\n{contract}"


def test_a_configured_contract_is_sent_exactly_as_stored():
    """The contract is a setting now, so what an operator typed is what the model gets --
    no defaulting, no merging with the built-in text, nothing else appended."""
    composed = compose_system_prompt("who I am", "  Answer in Latin.  ", brief="")
    assert composed == "who I am\n\nAnswer in Latin."


def test_the_brief_comes_first_then_the_notes_under_their_heading():
    """What every answer is for is the server's; the client's text is facts about one
    interview, so it is introduced as notes rather than read as a second set of rules."""
    composed = compose_system_prompt(
        "  Senior Network Engineer at Acme.  ", OUTPUT_CONTRACT, brief=ANSWER_BRIEF
    )
    assert composed == (
        f"{ANSWER_BRIEF}\n\n{NOTES_HEADING}\n\nSenior Network Engineer at Acme.\n\n"
        f"{OUTPUT_CONTRACT}"
    )


def test_blank_notes_leave_the_brief_and_contract():
    """The client's notes are optional now: the brief already says what an answer is for."""
    composed = compose_system_prompt("  ", OUTPUT_CONTRACT, brief=ANSWER_BRIEF)
    assert composed == f"{ANSWER_BRIEF}\n\n{OUTPUT_CONTRACT}"
    assert NOTES_HEADING not in composed


@pytest.mark.parametrize("contract", ["", "   \n\n  "])
def test_a_blank_contract_leaves_the_role_prompt_alone(contract):
    """Blanking the setting means "append nothing" rather than "append the default".

    An operator measuring what the contract buys needs to be able to turn it off, and a blank
    that silently restored the default would be the one edit with no visible effect. Note the
    trailing blank lines go too: the engine sends this as the system message verbatim.
    """
    assert compose_system_prompt("who I am", contract, brief="") == "who I am"


# ---------------------------------------------------------------- the user turn


def test_the_ask_key_ends_the_user_turn_with_the_default_question():
    assert user_turn("They: why us?") == TRANSCRIPT_PREAMBLE + "They: why us?" + ASK_SUFFIX


def test_a_typed_question_replaces_the_default_one():
    turn = user_turn("They: why us?", "  How do I answer about salary?  ")
    assert turn.endswith(
        "They: why us?\n\nMy question, typed just now: How do I answer about salary?"
    )
    assert ASK_SUFFIX not in turn


def test_a_blank_typed_question_is_the_ask_key():
    assert user_turn("They: why us?", "  ") == user_turn("They: why us?")


def test_a_note_follows_the_question_and_ends_the_user_turn():
    turn = user_turn("They: why us?", "explain the code", note="(a reminder)")
    assert turn.endswith(f"{TYPED_QUESTION_LABEL} explain the code\n\n(a reminder)")
    assert user_turn("They: why us?", note="  ") == user_turn("They: why us?")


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
        (413, "answer_too_large"),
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


async def test_a_provider_that_will_not_serve_this_location_says_so():
    """Gemini's answer from an unsupported region is a 400, and it is not the model's fault."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(
            400,
            json=[
                {
                    "error": {
                        "code": 400,
                        "message": "User location is not supported for the API use.",
                        "status": "FAILED_PRECONDITION",
                    }
                }
            ],
        )

    p = KeyPool("testprov", ("k1", "k2"))
    eng = engine(handler, pool=p, retries=0)
    with pytest.raises(AnswerError) as excinfo:
        await collect(eng)
    await eng.shutdown()
    assert excinfo.value.code == "answer_region"
    assert "answer_provider" in str(excinfo.value) and "check answer_model" not in str(
        excinfo.value
    )
    # Every key fails the same way from here: none is cooled for it.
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


def _gemini_body(
    quota_id: str | None,
    message: str = "You exceeded your current quota, please check your plan and billing details.",
) -> list:
    details = [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "41s"}]
    if quota_id:
        details.insert(
            0,
            {
                "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                "violations": [{"quotaId": quota_id}],
            },
        )
    return [
        {
            "error": {
                "code": 429,
                "message": message,
                "status": "RESOURCE_EXHAUSTED",
                "details": details,
            }
        }
    ]


@pytest.mark.parametrize(
    ("body", "code", "state", "retry_after"),
    [
        (
            _gemini_body("GenerateRequestsPerMinutePerProjectPerModel-FreeTier"),
            "answer_rate_limited",
            "rate_limited",
            41.0,
        ),
        (
            _gemini_body("GenerateContentInputTokensPerModelPerMinute-FreeTier"),
            "answer_rate_limited",
            "rate_limited",
            41.0,
        ),
        # No details: the common case, and the one that lifts by itself.
        (_gemini_body(None), "answer_rate_limited", "rate_limited", 41.0),
        (
            _gemini_body("GenerateRequestsPerDayPerProjectPerModel-FreeTier"),
            "answer_quota",
            "exhausted",
            None,
        ),
        (
            _gemini_body(
                "GenerateRequestsPerMinutePerProjectPerModel-FreeTier",
                message="Quota exceeded for metric: x, limit: 0, model: gemini-pro",
            ),
            "answer_quota",
            "exhausted",
            None,
        ),
    ],
)
async def test_gemini_429s_are_read_by_the_quota_they_name(body, code, state, retry_after):
    """Gemini says "quota ... billing" for every 429; only the details say which window."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json=body)

    p = KeyPool("gemini", ("k1",))
    eng = engine(handler, pool=p, retries=0)
    with pytest.raises(AnswerError) as excinfo:
        await collect(eng)
    await eng.shutdown()
    assert excinfo.value.code == code
    assert excinfo.value.retry_after == retry_after
    assert p.health()[0].state == state
    # The provider's sentence, not the Python repr of the list it came in.
    assert "[{" not in str(excinfo.value)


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
        # One model: Groq counts limits per model, so two would not share this one.
        answer_model="openai/gpt-oss-120b",
        answer_quick_model="openai/gpt-oss-120b",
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


# ---------------------------------------------------------------- screen analysis

IMAGE = "data:image/jpeg;base64,/9j/AAAA"


def test_screen_text_sits_between_the_transcript_and_the_question():
    """The question stays the last thing the model reads, whichever kind it is."""
    turn = user_turn("They: solve this", screen="Reverse a linked list.")
    assert turn == (
        TRANSCRIPT_PREAMBLE
        + "They: solve this"
        + f"\n\n{SCREEN_LABEL}\nReverse a linked list."
        + ASK_SUFFIX
    )
    typed = user_turn("They: solve this", "In O(1) space?", screen="Reverse a linked list.")
    assert typed.endswith(
        f"{SCREEN_LABEL}\nReverse a linked list.\n\n{TYPED_QUESTION_LABEL} In O(1) space?"
    )


def test_no_screen_text_leaves_the_user_turn_unchanged():
    assert user_turn("They: why us?", screen=None) == user_turn("They: why us?")
    assert user_turn("They: why us?", screen="   ") == user_turn("They: why us?")


@pytest.mark.parametrize("analysis", ["NOTHING", "  nothing.\n", "**NOTHING**", ""])
def test_nothing_on_screen_adds_nothing(analysis):
    assert screen_text(analysis) is None


def test_a_real_analysis_is_kept_trimmed():
    assert screen_text("  def f(): pass\n") == "def f(): pass"
    # Only the bare word means nothing: a problem that mentions it is still a problem.
    assert screen_text("Return NOTHING if empty") == "Return NOTHING if empty"


async def test_the_screenshot_is_sent_as_an_image_part():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return sse_response([chunk("Reverse a list"), "data: [DONE]"])

    eng = build_screen_engine(
        settings(screen_provider="gemini", gemini_api_keys=["k"]),
        transport=httpx.MockTransport(handler),
    )
    assert eng is not None
    text = "".join(
        [piece async for piece in eng.read_image(system_prompt=SCREEN_PROMPT, images=[IMAGE])]
    )
    await eng.shutdown()
    assert text == "Reverse a list"
    body = seen["body"]
    assert body["model"] == SCREEN_DEFAULT_MODELS["gemini"]
    assert body["messages"][0] == {"role": "system", "content": SCREEN_PROMPT}
    content = body["messages"][1]["content"]
    assert content[1] == {"type": "image_url", "image_url": {"url": IMAGE}}
    # No transcript unless one was given.
    assert SCREEN_CONTEXT_LABEL not in content[0]["text"]
    assert body["temperature"] == 0.0
    assert body["max_completion_tokens"] == 2048


async def test_the_transcript_tail_goes_with_the_screenshot_when_given():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return sse_response([chunk("ok"), "data: [DONE]"])

    eng = build_screen_engine(
        settings(screen_provider="gemini", gemini_api_keys=["k"]),
        transport=httpx.MockTransport(handler),
    )
    assert eng is not None
    async for _ in eng.read_image(
        system_prompt=SCREEN_PROMPT, images=[IMAGE], context="They: look at part two"
    ):
        pass
    await eng.shutdown()
    text = seen["body"]["messages"][1]["content"][0]["text"]
    assert text.startswith(SCREEN_CONTEXT_LABEL)
    assert "They: look at part two" in text


def test_the_typed_question_goes_with_the_screenshot_when_given():
    from contracts import SCREEN_QUESTION_LABEL

    content = screen_user_content(IMAGE, "They: look at part two", "analyze this page")
    text = content[0]["text"]
    assert text.index(SCREEN_CONTEXT_LABEL) < text.index(SCREEN_QUESTION_LABEL)
    assert f"{SCREEN_QUESTION_LABEL}\n\nanalyze this page" in text
    assert text.endswith("The screenshot:")
    assert content[1] == {"type": "image_url", "image_url": {"url": IMAGE}}
    assert SCREEN_QUESTION_LABEL not in screen_user_content(IMAGE)[0]["text"]
    assert screen_user_content(IMAGE)[0]["text"] == "The screenshot:"


def test_the_screen_prompt_reads_what_a_typed_question_is_about():
    prompt = " ".join(SCREEN_PROMPT.split())
    assert "what the interviewer said last, and what the candidate typed" in prompt
    assert "even when it does not look like part of an interview" in prompt
    assert "to what the interviewer said or to what the candidate typed, reply with" in prompt


def test_the_interviewers_latest_lines_are_picked_out_for_the_screen():
    from answers import interviewer_lines

    transcript = "\n".join(
        [
            "They: tell me about yourself",
            "You: I have ten years in networking",
            "[My screen at this point:]",
            "They: not a real line, inside a screen reading",
            "[End of screen]",
            "They: look at the page I shared",
            "You: sure",
            "They (still speaking): what stands out in the second chart",
        ]
    )
    assert interviewer_lines(transcript, max_chars=600) == "\n".join(
        [
            "They: tell me about yourself",
            "They: look at the page I shared",
            "They (still speaking): what stands out in the second chart",
        ]
    )
    # Newest first: the budget drops the oldest line, never a newer one.
    assert interviewer_lines(transcript, max_chars=100) == "\n".join(
        [
            "They: look at the page I shared",
            "They (still speaking): what stands out in the second chart",
        ]
    )
    # One line over the budget keeps its end, where the question is.
    assert interviewer_lines(transcript, max_chars=20) == " in the second chart"
    assert interviewer_lines("You: only me", max_chars=600) is None
    assert interviewer_lines("", max_chars=600) is None
    assert interviewer_lines(transcript, max_chars=0) is None


def test_the_screen_engine_defaults_to_gemini_flash():
    assert LlmSettings().screen_provider == "gemini"
    eng = build_screen_engine(settings(gemini_api_keys=["k"]))
    assert eng is not None
    assert eng.description == "gemini:gemini-3.5-flash"


def test_the_screen_engine_is_off_without_a_key_or_when_turned_off():
    assert build_screen_engine(settings()) is None
    assert build_screen_engine(settings(screen_provider="off", gemini_api_keys=["k"])) is None


def test_the_screen_model_can_be_overridden():
    eng = build_screen_engine(
        settings(screen_provider="groq", groq_api_keys=["k"], screen_model="x/vision")
    )
    assert eng is not None
    assert eng.model == "x/vision"


def test_only_the_answer_contract_mentions_the_screen_label():
    """The answer proper is told what the screen section is; the pre-answer that the screen is
    not something it can see."""
    full, quick = " ".join(OUTPUT_CONTRACT.split()), " ".join(QUICK_OUTPUT_CONTRACT.split())
    assert SCREEN_LABEL in full
    assert "cannot see my screen as it is now" in quick
    # Neither stage may tell the candidate to say they cannot see their own screen.
    assert "never say that you cannot" in full
    assert "Never say that you cannot see the screen" in quick


def test_every_stage_is_told_what_a_screen_reading_in_the_transcript_is():
    from transcript import SCREEN_TURN_END, SCREEN_TURN_START

    for text in (ANSWER_BRIEF, QUICK_OUTPUT_CONTRACT):
        flat = " ".join(text.split())
        assert f'"{SCREEN_TURN_START}"' in flat and f'"{SCREEN_TURN_END}"' in flat
    assert "the screen right now wins" in " ".join(OUTPUT_CONTRACT.split())


# ---------------------------------------------------------------- screen readings in the tail


def _screen(*lines: str) -> str:
    from transcript import SCREEN_TURN_END, SCREEN_TURN_START

    return "\n".join([SCREEN_TURN_START, *lines, SCREEN_TURN_END])


def test_the_tail_keeps_a_screen_reading_whole_or_not_at_all():
    block = _screen("def bfs(graph):", "    pass")
    transcript = "\n".join(["They: " + "x" * 200, block, "They: implement it"])
    # Room for the block and the question, not the long line before them.
    tail = recent_transcript(transcript, max_chars=len(block) + 60)
    assert tail.endswith(block + "\nThey: implement it")
    # Room for the question and part of the block: the block goes, never half of it.
    tail = recent_transcript(transcript, max_chars=len(block) + 10)
    assert "def bfs" not in tail
    assert tail.endswith("They: implement it")


def test_a_last_screen_reading_too_big_for_the_tail_is_skipped_not_cut():
    block = _screen("x" * 500)
    transcript = "\n".join(["They: the question", block])
    tail = recent_transcript(transcript, max_chars=120)
    assert "x" * 10 not in tail
    assert tail.endswith("They: the question")


def test_several_screenshots_go_numbered_in_the_order_taken():
    second = "data:image/png;base64,c2Vjb25k"
    content = screen_user_content([IMAGE, second], None, "explain this diagram")
    assert content[0]["text"].endswith("2 screenshots, in the order they were taken.")
    assert "explain this diagram" in content[0]["text"]
    assert content[1:] == [
        {"type": "text", "text": "Screenshot 1:"},
        {"type": "image_url", "image_url": {"url": IMAGE}},
        {"type": "text", "text": "Screenshot 2:"},
        {"type": "image_url", "image_url": {"url": second}},
    ]
    # One screenshot in a list is the one-screenshot request, unchanged.
    assert screen_user_content([IMAGE]) == screen_user_content(IMAGE)


async def test_a_read_of_several_screenshots_can_raise_the_token_cap():
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        return sse_response([chunk("ok"), "data: [DONE]"])

    eng = build_screen_engine(
        settings(screen_provider="gemini", gemini_api_keys=["k"]),
        transport=httpx.MockTransport(handler),
    )
    assert eng is not None
    async for _ in eng.read_image(
        system_prompt=SCREEN_PROMPT, images=[IMAGE, IMAGE], max_tokens=4096
    ):
        pass
    await eng.shutdown()
    assert seen["body"]["max_completion_tokens"] == 4096
    assert len([p for p in seen["body"]["messages"][1]["content"] if p["type"] == "image_url"]) == 2


def test_the_screen_prompt_reads_several_screenshots_as_one():
    prompt = " ".join(SCREEN_PROMPT.split())
    assert "There may be one screenshot or several" in prompt
    assert "Copy each thing once and whole" in prompt
    assert "enough to redraw it from your text alone" in prompt
    assert prompt.endswith("reply with exactly the word NOTHING.")


async def test_gemini_says_its_daily_limit_and_the_pool_learns_it():
    body = _gemini_body("GenerateRequestsPerDayPerProjectPerModel-FreeTier")
    body[0]["error"]["details"][0]["violations"][0]["quotaValue"] = "20"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json=body)

    p = KeyPool("gemini", ("k1",))
    eng = engine(handler, pool=p, retries=0)
    with pytest.raises(AnswerError) as excinfo:
        await collect(eng)
    await eng.shutdown()
    assert excinfo.value.daily_limit == 20
    assert p.daily_limit("test-model") == 20
    # Quota for this model only: the key is still good for another.
    assert not p.spent("another-model") and p.spent("test-model")


GROQ_TPD = {
    "error": {
        "message": "Rate limit reached for model `openai/gpt-oss-20b` in organization `org_x` "
        "service tier `on_demand` on tokens per day (TPD): Limit 200000, Used 199912, "
        "Requested 2345. Please try again in 25m5.3s.",
        "type": "tokens",
        "code": "rate_limit_exceeded",
    }
}


async def test_a_groq_daily_token_cap_is_a_rate_limit_the_pool_learns_a_day_from():
    # Made at 23:59 Pacific, so the pool counts the whole of the next day.
    wall = [1793084340.0]
    p = KeyPool("groq", ("k1",), wall=lambda: wall[0])
    wall[0] += 120
    for _ in range(40):
        p.report_ok(p.acquire(model="test-model"))

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json=GROQ_TPD, headers={"Retry-After": "1505"})

    eng = engine(handler, pool=p, retries=0)
    with pytest.raises(AnswerError) as caught:
        await collect(eng)
    await eng.shutdown()
    assert caught.value.code == "answer_rate_limited" and caught.value.day_window
    assert "tokens per day" in str(caught.value) and caught.value.retry_after == 1505
    # In requests, the key's day was what it managed today.
    assert p.daily_limit("test-model") == 40


async def test_a_groq_token_cap_after_a_restart_is_not_taken_for_the_days_limit():
    # Made partway through the day, on a key earlier requests had nearly spent: one request
    # gets through, then the cap. That is not a day of one request.
    p = KeyPool("groq", ("k1",))
    p.report_ok(p.acquire(model="test-model"))

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json=GROQ_TPD, headers={"Retry-After": "1505"})

    eng = engine(handler, pool=p, retries=0)
    with pytest.raises(AnswerError) as caught:
        await collect(eng)
    await eng.shutdown()
    assert caught.value.day_window
    assert p.daily_limit("test-model") is None
    # It still cools, as any key the provider has turned away does.
    assert p.ready_in("test-model") > 60


async def test_a_groq_daily_request_cap_names_the_limit():
    body = {
        "error": {
            "message": "Rate limit reached ... on requests per day (RPD): Limit 1000, "
            "Used 1000, Requested 1. Please try again in 1m26s."
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, json=body)

    p = KeyPool("groq", ("k1",))
    eng = engine(handler, pool=p, retries=0)
    with pytest.raises(AnswerError) as caught:
        await collect(eng)
    await eng.shutdown()
    assert caught.value.daily_limit == 1000 and caught.value.day_window
    assert p.daily_limit("test-model") == 1000
    assert p.used_today(fingerprint("k1"), "test-model") == 1000
