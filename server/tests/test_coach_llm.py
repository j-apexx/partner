"""The coach's model client: structured output over the answer providers' own engine."""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import BaseModel

from coach.llm import (
    CoachLlm,
    CoachModelError,
    _Engine,
    build_coach_model,
    extract_json,
    inline_schema,
)
from config import LlmSettings
from keypool import KeyPool
from runtime import LlmRuntime


class Verdict(BaseModel):
    winner: str
    score: float


class Nested(BaseModel):
    items: list[Verdict]


def sse(text: str) -> bytes:
    chunks = [text[i : i + 7] for i in range(0, len(text), 7)]
    lines = [
        "data: " + json.dumps({"choices": [{"delta": {"content": c}, "finish_reason": None}]})
        for c in chunks
    ]
    lines.append("data: [DONE]")
    return ("\n\n".join(lines) + "\n\n").encode()


def model_with(handler, keys=("k1", "k2")) -> CoachLlm:
    engine = _Engine(
        keys=KeyPool("gemini", keys),
        key_attempts=len(keys),
        base_url="https://example.test/v1",
        model="gemini-test",
        provider="gemini",
        reasoning_effort="high",
        transport=httpx.MockTransport(handler),
    )
    return CoachLlm(engine=engine, timeout_s=5.0, pool=engine._keys)


async def test_a_reply_is_validated_against_the_schema_and_streamed():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, content=sse('{"winner": "A", "score": 7}'))

    model = model_with(handler)
    pieces = []
    result = await model.json(
        Verdict, system="judge", user="these", label="t", on_text=pieces.append
    )
    assert result == Verdict(winner="A", score=7)
    assert "".join(pieces) == '{"winner": "A", "score": 7}'
    body = bodies[0]
    assert body["response_format"]["type"] == "json_schema"
    assert body["reasoning_effort"] == "high"
    # The schema is in the prompt too, for a provider that ignores response_format.
    assert '"winner"' in body["messages"][0]["content"]
    assert model.usage.calls == 1 and model.usage.received_chars > 0


async def test_an_unusable_reply_is_asked_for_again_once():
    replies = iter(['{"winner": "A"}', 'Sure! ```json\n{"winner": "B", "score": 3}\n```'])

    def handler(request):
        return httpx.Response(200, content=sse(next(replies)))

    model = model_with(handler)
    assert await model.json(Verdict, system="s", user="u", label="t") == Verdict(
        winner="B", score=3
    )


async def test_two_unusable_replies_fail_the_call():
    def handler(request):
        return httpx.Response(200, content=sse("not json at all"))

    with pytest.raises(CoachModelError) as caught:
        await model_with(handler).json(Verdict, system="s", user="u", label="t")
    assert caught.value.code == "bad_reply"


async def test_a_provider_that_refuses_a_schema_gets_json_mode_then_nothing():
    formats = []

    def handler(request):
        body = json.loads(request.content)
        formats.append((body.get("response_format") or {}).get("type"))
        if body.get("response_format"):
            return httpx.Response(
                400, json={"error": {"message": "response_format is not supported"}}
            )
        return httpx.Response(200, content=sse('{"winner": "A", "score": 5}'))

    model = model_with(handler)
    assert (await model.json(Verdict, system="s", user="u", label="t")).winner == "A"
    assert formats == ["json_schema", "json_object", None]
    # Remembered: the next call starts where the last one ended up.
    formats.clear()
    await model.json(Verdict, system="s", user="u", label="t")
    assert formats == [None]


async def test_a_rate_limited_key_fails_over_to_the_next():
    used = []

    def handler(request):
        key = request.headers["authorization"].split()[1]
        used.append(key)
        if key == "k1":
            return httpx.Response(429, json={"error": {"message": "slow down"}})
        return httpx.Response(200, content=sse('{"winner": "A", "score": 5}'))

    await model_with(handler).json(Verdict, system="s", user="u", label="t")
    assert used == ["k1", "k2"]


async def test_a_call_every_key_rate_limits_waits_and_tries_again(monkeypatch):
    calls = []
    waited = []

    async def no_sleep(seconds):
        waited.append(seconds)

    monkeypatch.setattr("coach.llm.asyncio.sleep", no_sleep)

    def handler(request):
        calls.append(request)
        if len(calls) <= 2:
            return httpx.Response(
                429, headers={"retry-after": "7"}, json={"error": {"message": "slow down"}}
            )
        return httpx.Response(200, content=sse('{"winner": "B", "score": 4}'))

    model = model_with(handler, keys=("k1",))
    model.engine._key_attempts = 1
    reply = await model.json(Verdict, system="s", user="u", label="t")
    assert reply.winner == "B"
    assert waited and all(w <= 90 for w in waited)
    assert model.usage.failures == 0


async def test_a_rate_limit_that_outlasts_the_waits_fails_the_call(monkeypatch):
    async def no_sleep(seconds):
        return None

    monkeypatch.setattr("coach.llm.asyncio.sleep", no_sleep)

    def handler(request):
        return httpx.Response(429, json={"error": {"message": "slow down"}})

    model = model_with(handler, keys=("k1",))
    with pytest.raises(CoachModelError) as caught:
        await model.json(Verdict, system="s", user="u", label="t")
    assert caught.value.code == "answer_rate_limited"


def gemini_429(window: str, delay: str = "37s") -> httpx.Response:
    """Gemini's 429 as its OpenAI-compatible endpoint sends it: in a list, worded the same for
    every window, with the window only in the details."""
    quota_id = f"GenerateRequestsPer{window}PerProjectPerModel-FreeTier"
    return httpx.Response(
        429,
        json=[
            {
                "error": {
                    "code": 429,
                    "message": "You exceeded your current quota, please check your plan and "
                    "billing details. For more information on this error, head to: "
                    "https://ai.google.dev/gemini-api/docs/rate-limits.",
                    "status": "RESOURCE_EXHAUSTED",
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.QuotaFailure",
                            "violations": [{"quotaId": quota_id}],
                        },
                        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay},
                    ],
                }
            }
        ],
    )


async def test_gemini_per_minute_limits_on_every_key_are_waited_out(monkeypatch):
    """The failure behind "tried 3 of 5 gemini keys": a per-minute limit is not a spent key."""
    used, waited = [], []

    async def no_sleep(seconds):
        waited.append(seconds)

    monkeypatch.setattr("coach.llm.asyncio.sleep", no_sleep)

    def handler(request):
        used.append(request.headers["authorization"].split()[1])
        if len(used) <= 5:
            return gemini_429("Minute")
        return httpx.Response(200, content=sse('{"winner": "A", "score": 6}'))

    keys = tuple(f"key-{i}" for i in range(5))
    model = model_with(handler, keys=keys)
    assert (await model.json(Verdict, system="s", user="u", label="t")).winner == "A"
    # Every key, then one wait for the soonest of them, then success.
    assert sorted(used[:5]) == sorted(keys)
    assert len(waited) == 1 and 30 <= waited[0] <= 37
    assert all(h.state == "ok" or h.state == "rate_limited" for h in model.pool.health())


async def test_gemini_keys_out_for_the_day_fail_fast(monkeypatch):
    waited = []

    async def no_sleep(seconds):
        waited.append(seconds)

    monkeypatch.setattr("coach.llm.asyncio.sleep", no_sleep)

    model = model_with(lambda request: gemini_429("Day"), keys=("k1", "k2", "k3"))
    with pytest.raises(CoachModelError) as caught:
        await model.json(Verdict, system="s", user="u", label="t")
    assert caught.value.code == "answer_quota"
    assert "daily quota" in str(caught.value) and "tried 3 of 3" in str(caught.value)
    assert waited == []


async def test_one_key_out_for_the_minute_is_worth_a_wait_even_if_the_rest_are_spent(monkeypatch):
    used, waited = [], []

    async def no_sleep(seconds):
        waited.append(seconds)

    monkeypatch.setattr("coach.llm.asyncio.sleep", no_sleep)

    def handler(request):
        key = request.headers["authorization"].split()[1]
        used.append(key)
        if key == "k1" and len(used) > 3:
            return httpx.Response(200, content=sse('{"winner": "A", "score": 6}'))
        return gemini_429("Minute" if key == "k1" else "Day", delay="12s")

    model = model_with(handler, keys=("k1", "k2", "k3"))
    assert (await model.json(Verdict, system="s", user="u", label="t")).winner == "A"
    assert used[:3] == ["k1", "k2", "k3"] and used[3] == "k1"
    assert len(waited) == 1 and waited[0] <= 12


def test_the_schema_has_no_references_left():
    schema = inline_schema(Nested)
    text = json.dumps(schema)
    assert "$ref" not in text and "$defs" not in text and "title" not in text
    assert schema["properties"]["items"]["items"]["properties"]["winner"]["type"] == "string"


def test_extract_json_tolerates_fences_and_prose():
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert extract_json('Here you go: {"a": {"b": 2}} hope that helps') == {"a": {"b": 2}}
    with pytest.raises(ValueError):
        extract_json("nothing here")


def test_no_key_means_no_coach():
    bare = LlmRuntime(settings=LlmSettings(), answer_engine=None, quick_answer_engine=None)
    assert build_coach_model(bare) is None
    settings = LlmSettings(gemini_api_keys=["k"])
    model = build_coach_model(
        LlmRuntime(
            settings=settings,
            answer_engine=None,
            quick_answer_engine=None,
            pools={"gemini": KeyPool("gemini", ["k"])},
        )
    )
    assert model is not None and model.description == "gemini:gemini-3.5-flash"
