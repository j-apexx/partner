"""The coach's model client: structured output over the answer providers' own engine."""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import BaseModel

from coach.llm import (
    CoachLlm,
    CoachModelError,
    FallbackShare,
    _Engine,
    build_coach_model,
    extract_json,
    inline_schema,
)
from coach.pacer import Pacer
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


def gemini_429(window: str, delay: str = "37s", limit: int = 20) -> httpx.Response:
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
                            "violations": [{"quotaId": quota_id, "quotaValue": str(limit)}],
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


def model_with_fallback(handler, keys=("k1", "k2"), *, share=0.5, daily_limit=0) -> CoachLlm:
    pool = KeyPool("gemini", keys)

    def engine(model, source):
        return _Engine(
            keys=source,
            base_url="https://example.test/v1",
            model=model,
            provider="gemini",
            key_attempts=len(keys),
            transport=httpx.MockTransport(handler),
        )

    share_ = FallbackShare(pool, "lite", share=share, daily_limit=daily_limit)
    return CoachLlm(
        engine=engine("flash", pool),
        timeout_s=5.0,
        pool=pool,
        fallback=engine("lite", share_),
        fallback_keys=share_,
    )


def asked(request) -> tuple[str, str]:
    return json.loads(request.content)["model"], request.headers["authorization"].split()[1]


OK = '{"winner": "A", "score": 6}'


@pytest.fixture
def no_sleep(monkeypatch):
    waited: list[float] = []

    async def sleep(seconds):
        waited.append(seconds)

    monkeypatch.setattr("coach.llm.asyncio.sleep", sleep)
    return waited


async def test_a_model_out_for_the_day_falls_back_and_says_so(no_sleep):
    seen = []

    def handler(request):
        seen.append(asked(request))
        if seen[-1][0] == "flash":
            return gemini_429("Day")
        return httpx.Response(200, content=sse(OK))

    model = model_with_fallback(handler)
    assert (await model.json(Verdict, system="s", user="u", label="t")).winner == "A"
    assert [m for m, _ in seen] == ["flash", "flash", "lite"]
    assert no_sleep == []
    assert model.usage.by_model == {"flash": 1, "lite": 1}
    assert len(model.notices) == 1 and "today's quota" in model.notices[0]
    # The next call does not ask the spent model again.
    seen.clear()
    await model.json(Verdict, system="s", user="u", label="t")
    assert [m for m, _ in seen] == ["lite"]


async def test_a_per_minute_limit_is_waited_out_on_the_coachs_own_model(no_sleep):
    seen = []

    def handler(request):
        seen.append(asked(request))
        if len(seen) <= 2:
            return gemini_429("Minute", delay="9s")
        return httpx.Response(200, content=sse(OK))

    model = model_with_fallback(handler)
    await model.json(Verdict, system="s", user="u", label="t")
    assert [m for m, _ in seen] == ["flash", "flash", "flash"]
    assert len(no_sleep) == 1 and no_sleep[0] <= 9


async def test_the_fallback_keeps_to_its_share_of_each_keys_day(no_sleep):
    seen = []

    def handler(request):
        seen.append(asked(request))
        if seen[-1][0] == "flash":
            return gemini_429("Day")
        return httpx.Response(200, content=sse(OK))

    # 4 requests a day per key, half for the coach: 2 per key, 4 in all.
    model = model_with_fallback(handler, daily_limit=4)
    for _ in range(4):
        await model.json(Verdict, system="s", user="u", label="t")
    lite = [k for m, k in seen if m == "lite"]
    assert sorted(lite) == ["k1", "k1", "k2", "k2"]
    with pytest.raises(CoachModelError) as caught:
        await model.json(Verdict, system="s", user="u", label="t")
    assert caught.value.code == "answer_quota"
    assert "kept for live interviews" in str(caught.value)
    assert len([m for m, _ in seen if m == "lite"]) == 4


async def test_live_answers_count_against_the_share_too(no_sleep):
    def handler(request):
        if asked(request)[0] == "flash":
            return gemini_429("Day")
        return httpx.Response(200, content=sse(OK))

    model = model_with_fallback(handler, keys=("k1",), daily_limit=4)
    # Two live answers on the same model, through the same pool, already today.
    for _ in range(2):
        model.pool.report_ok(model.pool.acquire(model="lite"))
    with pytest.raises(CoachModelError):
        await model.json(Verdict, system="s", user="u", label="t")


async def test_an_unknown_limit_is_learned_on_one_key_not_all(no_sleep):
    """Until the provider says the limit, the coach spends one key at a time."""
    seen = []
    lite_used: dict[str, int] = {}

    def handler(request):
        m, k = asked(request)
        seen.append((m, k))
        if m == "flash":
            return gemini_429("Day")
        lite_used[k] = lite_used.get(k, 0) + 1
        if lite_used[k] > 6:
            return gemini_429("Day", limit=6)
        return httpx.Response(200, content=sse(OK))

    model = model_with_fallback(handler, keys=("k1", "k2", "k3"))
    for _ in range(7):
        await model.json(Verdict, system="s", user="u", label="t")
    lite = [k for m, k in seen if m == "lite"]
    # k1 until Google said "6 a day"; then the others, each up to half of it.
    assert lite[:7] == ["k1"] * 7
    assert model.pool.daily_limit("lite") == 6
    assert model.fallback_keys.cap() == 3
    assert lite[7] in ("k2", "k3")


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
    assert model.fallback is not None and model.fallback.model == "gemini-3.5-flash-lite"
    assert model.fallback_keys.share == 0.5


def test_the_fallback_can_be_turned_off():
    settings = LlmSettings(gemini_api_keys=["k"], coach_fallback_model="off")
    model = build_coach_model(
        LlmRuntime(
            settings=settings,
            answer_engine=None,
            quick_answer_engine=None,
            pools={"gemini": KeyPool("gemini", ["k"])},
        )
    )
    assert model is not None and model.fallback is None


async def test_a_dropped_connection_is_waited_out_rather_than_failing_the_call(no_sleep):
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) <= 3:
            raise httpx.ReadError("")
        return httpx.Response(200, content=sse('{"winner": "A", "score": 6}'))

    model = model_with(handler, keys=("k1",))
    reply = await model.json(Verdict, system="s", user="u", label="t")
    assert reply.winner == "A"
    assert no_sleep and model.usage.failures == 0


async def test_an_empty_transport_error_still_names_what_failed(no_sleep):
    def handler(request):
        raise httpx.ReadError("")

    model = model_with(handler, keys=("k1",))
    with pytest.raises(CoachModelError) as caught:
        await model.json(Verdict, system="s", user="u", label="t")
    assert caught.value.code == "answer_upstream" and caught.value.retryable
    assert str(caught.value).endswith("ReadError")


async def test_a_day_spent_on_every_key_is_not_worth_retrying(no_sleep):
    model = model_with(lambda request: gemini_429("Day"), keys=("k1", "k2"))
    with pytest.raises(CoachModelError) as caught:
        await model.json(Verdict, system="s", user="u", label="t")
    assert caught.value.code == "answer_quota" and not caught.value.retryable


HIGH_DEMAND = {
    "error": {
        "code": 503,
        "message": "This model is currently experiencing high demand. Spikes in demand are "
        "usually temporary. Please try again later.",
        "status": "UNAVAILABLE",
    }
}


async def test_a_503_for_high_demand_is_waited_out(no_sleep):
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) <= 6:
            return httpx.Response(503, json=HIGH_DEMAND)
        return httpx.Response(200, content=sse('{"winner": "A", "score": 6}'))

    model = model_with(handler, keys=("k1",))
    reply = await model.json(Verdict, system="s", user="u", label="t")
    assert reply.winner == "A" and no_sleep


async def test_a_503_that_outlasts_the_waits_is_still_one_the_run_keeps_trying(no_sleep):
    from coach.runner import KEEP_TRYING

    model = model_with(lambda request: httpx.Response(503, json=HIGH_DEMAND), keys=("k1",))
    with pytest.raises(CoachModelError) as caught:
        await model.json(Verdict, system="s", user="u", label="t")
    assert "503" in str(caught.value) and caught.value.retryable
    assert caught.value.code in KEEP_TRYING


class CountingPacer(Pacer):
    def __init__(self) -> None:
        super().__init__(lambda: 0.0)
        self.turns = 0

    def turn(self):
        self.turns += 1
        return super().turn()


async def test_each_request_takes_a_turn_of_the_pacer_retries_included():
    replies = iter(['{"winner": "A"}', '{"winner": "B", "score": 3}'])

    def handler(request):
        return httpx.Response(200, content=sse(next(replies)))

    model = model_with(handler)
    model.pacer = pacer = CountingPacer()
    assert await model.json(Verdict, system="s", user="u", label="t") == Verdict(
        winner="B", score=3
    )
    assert pacer.turns == 2
