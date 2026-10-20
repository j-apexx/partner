"""What a configuration change does to a meeting that is already connected.

The promise is narrow and worth testing exactly: the *next* ask picks the change up, with no
reconnect, and an ask already running finishes under the configuration it started with. These
drive a `Session` directly rather than through the WebSocket, because that is the only way to
change the configuration *while* an ask is in flight.
"""

from __future__ import annotations

import asyncio

from conftest import FakeAnswerEngine, FakeTranscriber

from answers import VERDICT_MORE, compose_system_prompt
from config import LlmSettings, Settings
from contracts import ANSWER_BRIEF, OUTPUT_CONTRACT
from meeting_protocol import SOURCE_MIC
from runtime import LlmRuntime, LlmRuntimeHolder
from session import Session

PROMPT = "You are a candidate."
TRANSCRIPT = "They: tell me about yourself"


def llm_settings(**overrides) -> LlmSettings:
    """The answer configuration, which no longer has anything to do with the environment."""
    return LlmSettings(
        **{
            "answer_provider": "off",
            "answer_quick_provider": "off",
            "answer_delta_flush_ms": 0,
            **overrides,
        }
    )


def holder(engine, *, quick=None, **overrides) -> LlmRuntimeHolder:
    """A holder whose builders hand out successive scripted engines.

    `build_answer` ignores the settings except for deciding whether there is an engine at all,
    which is enough: what these tests care about is *which object* a given ask used.
    """
    base = llm_settings(**overrides)
    engines = iter(engine if isinstance(engine, list) else [engine])

    def build_answer(current, pools):
        return next(engines, None)

    def build_quick(current, pools, answer_engine):
        return quick if answer_engine is not None else None

    return LlmRuntimeHolder(
        initial=LlmRuntime(
            settings=base, answer_engine=build_answer(base, {}), quick_answer_engine=quick
        ),
        baseline=base,
        build_answer=build_answer,
        build_quick=build_quick,
        retire_grace_s=0.0,
    )


def session_for(llm: LlmRuntimeHolder) -> Session:
    return Session(
        session_id="test",
        # The environment half: the audio pipeline, which a configuration change never touches.
        settings=Settings(_env_file=None, caption_engine="off"),
        transcriber=FakeTranscriber(),
        sources=[SOURCE_MIC],
        llm=llm,
    )


async def answer(session: Session, ask_id="a1") -> list[dict]:
    """One ask, start to finish, as the frames the client would have seen."""
    session.on_ask(
        {"type": "ask", "ask_id": ask_id, "system_prompt": PROMPT, "transcript": TRANSCRIPT}
    )
    assert session._ask is not None
    await session._ask
    frames = []
    while not session.out.empty():
        frames.append(session.out.get_nowait())
    return frames


def text_of(frames: list[dict]) -> str:
    return "".join(f["text"] for f in frames if f["type"] == "answer_delta")


async def test_the_next_ask_uses_the_new_engine_without_a_reconnect():
    first = FakeAnswerEngine(["from the first engine"], description="fake:first")
    second = FakeAnswerEngine(["from the second engine"], description="fake:second")
    llm = holder([first, second], answer_provider="groq", groq_api_keys=["k"])
    session = session_for(llm)

    assert text_of(await answer(session, "a1")) == "from the first engine"
    await llm.apply({"answer_model": "something/new"}, reason="test")
    assert text_of(await answer(session, "a2")) == "from the second engine"
    await session.close()


async def test_an_ask_in_flight_keeps_the_configuration_it_started_with():
    """A change landing mid-answer must not retarget a stream the candidate is reading, and
    must not apply the new timeouts to the old engine."""
    first = FakeAnswerEngine(
        ["half an answer ", "and the rest"], first_delay=0.05, description="fake:first"
    )
    second = FakeAnswerEngine(["the new engine"], description="fake:second")
    llm = holder([first, second], answer_provider="groq", groq_api_keys=["k"])
    session = session_for(llm)

    session.on_ask(
        {"type": "ask", "ask_id": "a1", "system_prompt": PROMPT, "transcript": TRANSCRIPT}
    )
    # Between answer_start and the first delta.
    await asyncio.sleep(0)
    await llm.apply({"answer_model": "something/new"}, reason="test")
    await session._ask

    frames = []
    while not session.out.empty():
        frames.append(session.out.get_nowait())
    assert text_of(frames) == "half an answer and the rest"
    assert [f for f in frames if f["type"] == "answer_end"][0]["reason"] == "stop"
    await session.close()


async def test_turning_answers_off_refuses_the_next_ask_with_a_reason():
    engine = FakeAnswerEngine(["an answer"], description="fake:first")
    llm = holder([engine, None], answer_provider="groq", groq_api_keys=["k"])
    session = session_for(llm)

    assert text_of(await answer(session, "a1")) == "an answer"
    await llm.apply({"answer_provider": "off"}, reason="test")
    frames = await answer(session, "a2")

    # A refusal is a warning plus the terminal answer_end -- see Session._reject.
    warnings = [f for f in frames if f["type"] == "warning"]
    assert warnings and warnings[0]["code"] == "answer_unavailable"
    assert "/v1/config/llm/keys" in warnings[0]["message"]
    # Still exactly one answer_end, which is the invariant every path out of an ask shares.
    assert len([f for f in frames if f["type"] == "answer_end"]) == 1
    await session.close()


async def test_the_pre_answer_can_be_turned_off_between_asks():
    primary = FakeAnswerEngine(["the full answer"], description="fake:primary")
    bridge = FakeAnswerEngine(["MORE\n", "a bridge"], description="fake:bridge")
    llm = holder(
        [primary, primary],
        quick=bridge,
        answer_provider="groq",
        answer_quick_provider="groq",
        groq_api_keys=["k"],
    )
    session = session_for(llm)

    stages = {f.get("stage") for f in await answer(session, "a1") if f["type"] == "answer_delta"}
    assert stages == {"quick", "primary"}

    # The holder's `build_quick` returns None once there is no quick provider.
    llm._build_quick = lambda current, pools, answer_engine: None
    await llm.apply({"answer_quick_provider": "off"}, reason="test")

    frames = await answer(session, "a2")
    stages = {f.get("stage") for f in frames if f["type"] == "answer_delta"}
    assert stages == {"primary"}
    assert text_of(frames) == "the full answer"
    await session.close()


async def test_an_ask_path_setting_takes_effect_on_the_next_ask():
    """No rebuild involved: `answer_max_request_chars` is read from the snapshot in `on_ask`."""
    engine = FakeAnswerEngine(["ok"])
    llm = holder([engine, engine], answer_provider="groq", groq_api_keys=["k"])
    session = session_for(llm)

    assert text_of(await answer(session, "a1")) == "ok"
    await llm.apply({"answer_max_request_chars": 5}, reason="test")
    frames = await answer(session, "a2")
    warnings = [f for f in frames if f["type"] == "warning"]
    assert warnings and warnings[0]["code"] == "bad_ask"
    assert len([f for f in frames if f["type"] == "answer_end"]) == 1
    await session.close()


async def test_an_edited_output_contract_applies_to_the_next_ask():
    """The contracts are prose an operator edits mid-meeting, so this is the whole feature.

    Composed per ask rather than frozen into an engine, which is why it costs nothing -- see
    `test_the_ask_path_settings_need_no_rebuild` for that half.
    """
    engine = FakeAnswerEngine(["ok"])
    llm = holder([engine, engine], answer_provider="groq", groq_api_keys=["k"])
    session = session_for(llm)

    assert text_of(await answer(session, "a1")) == "ok"
    await llm.apply({"answer_output_contract": "Answer only in Latin."}, reason="test")
    assert text_of(await answer(session, "a2")) == "ok"

    assert engine.calls[0][0].endswith(OUTPUT_CONTRACT)
    assert engine.calls[1][0] == compose_system_prompt(
        PROMPT, "Answer only in Latin.", brief=ANSWER_BRIEF
    )
    await session.close()


async def test_each_stage_reads_its_own_contract_setting():
    """Two settings, and the stages must not be able to pick up each other's."""
    primary = FakeAnswerEngine(["the full answer"], first_delay=0.05)
    quick = FakeAnswerEngine([f"{VERDICT_MORE}\nthe bridge"])
    llm = holder(
        [primary],
        quick=quick,
        answer_provider="groq",
        answer_quick_provider="groq",
        groq_api_keys=["k"],
        answer_output_contract="Answer at length.",
        answer_quick_output_contract="Answer briefly.",
    )
    session = session_for(llm)

    await answer(session, "a1")

    assert primary.calls[0][0] == compose_system_prompt(
        PROMPT, "Answer at length.", brief=ANSWER_BRIEF
    )
    assert quick.calls[0][0] == compose_system_prompt(PROMPT, "Answer briefly.", brief=ANSWER_BRIEF)
    await session.close()


async def test_the_recorded_provider_is_the_one_that_answered():
    """The stage record has to describe the configuration the ask actually ran under, not the
    one in force by the time it was written."""
    engine = FakeAnswerEngine(["ok"])
    llm = holder([engine, engine], answer_provider="groq", groq_api_keys=["k"])
    session = session_for(llm)
    recorded: list = []
    session._recorder = _Recorder(recorded)

    await answer(session, "a1")
    await llm.apply({"answer_provider": "gemini", "gemini_api_keys": ["k2"]}, reason="test")
    await answer(session, "a2")

    assert [stage.provider for ask in recorded for stage in ask.stages] == ["groq", "gemini"]
    await session.close()


class _Recorder:
    """Collects `AskRecord`s; everything else is the null behaviour."""

    enabled = True
    owns_transcript = False

    def __init__(self, into: list) -> None:
        self._into = into

    async def prime(self) -> None:
        return None

    async def resolve_transcript(self, fallback):
        from store.records import ResolvedTranscript

        return ResolvedTranscript(text=fallback or "", source="client")

    async def append_final(self, **kwargs) -> None:
        return None

    def note_partial(self, source, text, start=None) -> None:
        return None

    def settle_partials(self, source, end) -> None:
        return None

    def discard(self, record) -> None:
        return None

    def record_ask(self, record) -> None:
        self._into.append(record)

    async def close(self, reason, *, audio=None) -> None:
        return None


async def test_the_recorded_stage_names_the_key_that_answered():
    """With several keys in rotation, "this ask failed" is a question about one key -- and the
    answer has to outlive the log line."""
    import httpx

    from answers import OpenAICompatibleAnswerEngine
    from keypool import KeyPool, fingerprint

    def handler(request: httpx.Request) -> httpx.Response:
        key = request.headers["authorization"].removeprefix("Bearer ")
        if key == "k1":
            return httpx.Response(429, json={})
        body = 'data: {"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n'
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    engine = OpenAICompatibleAnswerEngine(
        keys=KeyPool("testprov", ("k1", "k2")),
        base_url="https://example.invalid/v1",
        model="m",
        provider="testprov",
        retries=0,
        transport=httpx.MockTransport(handler),
    )
    llm = LlmRuntimeHolder.fixed(llm_settings(answer_provider="groq"), engine, None)
    session = session_for(llm)
    recorded: list = []
    session._recorder = _Recorder(recorded)

    assert text_of(await answer(session, "a1")) == "ok"
    await engine.shutdown()
    await session.close()

    stage = recorded[0].stages[0]
    # The key that answered, not the one that was rate limited first.
    assert stage.key_fingerprint == fingerprint("k2")
