"""Answer engine: SSE decoding and HTTP error handling. No network, no provider."""

from __future__ import annotations

import json

import httpx
import pytest

from answers import (
    OUTPUT_CONTRACT,
    AnswerError,
    OpenAICompatibleAnswerEngine,
    build_answer_engine,
    compose_system_prompt,
    parse_sse_delta,
)
from config import Settings

#: Settings reads these from the environment, so a developer with a real key exported would
#: otherwise see the factory tests fail for the wrong reason.
_ANSWER_ENV = (
    "MS_ANSWER_PROVIDER",
    "MS_ANSWER_MODEL",
    "MS_ANSWER_BASE_URL",
    "MS_GROQ_API_KEY",
    "GROQ_API_KEY",
    "MS_OPENROUTER_API_KEY",
    "OPENROUTER_API_KEY",
    "MS_GEMINI_API_KEY",
    "GEMINI_API_KEY",
)


@pytest.fixture(autouse=True)
def _no_answer_env(monkeypatch):
    for name in _ANSWER_ENV:
        monkeypatch.delenv(name, raising=False)


def settings(**overrides) -> Settings:
    """Settings with no ambient configuration at all.

    ``_env_file=None`` matters as much as clearing the variables above: `Settings` reads
    `.env` relative to the working directory, so a developer with a real `.env` next to the
    tests would otherwise configure the very thing these tests assert is unconfigured.
    """
    return Settings(_env_file=None, **overrides)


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


# ---------------------------------------------------------------- the engine


def engine(handler, **overrides) -> OpenAICompatibleAnswerEngine:
    return OpenAICompatibleAnswerEngine(
        api_key="test-key",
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
    with pytest.raises(AnswerError, match="MS_ANSWER_MODEL"):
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
    assert build_answer_engine(settings(answer_provider="groq", groq_api_key=None)) is None


def test_build_uses_the_provider_default_model():
    eng = build_answer_engine(settings(answer_provider="groq", groq_api_key="k"))
    assert eng is not None
    assert eng.model == "openai/gpt-oss-120b"
    assert eng.description == "groq:openai/gpt-oss-120b"


def test_build_honours_an_explicit_model():
    eng = build_answer_engine(
        settings(answer_provider="openrouter", openrouter_api_key="k", answer_model="x/y")
    )
    assert eng is not None
    assert eng.model == "x/y"


def test_provider_config_blanks_when_off():
    assert settings(answer_provider="off").answer_provider_config() == ("", None, "")


def test_answers_enabled_needs_both_a_provider_and_a_key():
    assert not settings(answer_provider="off", groq_api_key="k").answers_enabled()
    assert not settings(answer_provider="groq").answers_enabled()
    assert settings(answer_provider="gemini", gemini_api_key="k").answers_enabled()
