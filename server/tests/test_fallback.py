"""The fallback answer: a second provider takes over when the answer's own is slow or fails."""

from __future__ import annotations

import pytest
from conftest import FakeAnswerEngine, FakePersistence, speech
from test_stream import ask, drain_answer, hello, make_client, next_of, send_audio

import session as session_module
from answers import AnswerError, build_fallback_answer_engine, too_large_numbers, user_turn
from config import LlmSettings
from meeting_protocol import SOURCE_MIC

#: The shortest allowed, so a "slow" answer costs each test about a second.
AFTER_S = 0.5


def run_ask(primary, fallback, *, transcript=None, **overrides):
    """One ask through a session with both engines; returns (text, reason, stages, frames)."""
    persistence = FakePersistence(turns=[])
    frames: list[dict] = []
    with make_client(
        answer_engine=primary,
        fallback_answer_engine=fallback,
        persistence=persistence,
        answer_fallback_after_s=AFTER_S,
        **overrides,
    ) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            if transcript is None:
                ask(ws)
            else:
                ask(ws, transcript=transcript)
            text, reason = "", None
            for _ in range(200):
                message = ws.receive_json()
                frames.append(message)
                if message.get("type") == "answer_delta":
                    text += message["text"]
                if message.get("type") == "answer_end":
                    reason = message["reason"]
                    break
    stages = {stage.stage: stage for stage in persistence.recorder.asks[0].stages}
    return text, reason, stages, frames


def test_a_fast_answer_never_starts_the_fallback():
    primary = FakeAnswerEngine(["From the answer."])
    fallback = FakeAnswerEngine(["From the fallback."])
    text, reason, stages, _ = run_ask(primary, fallback)

    assert (text, reason) == ("From the answer.", "stop")
    assert fallback.calls == []
    assert "fallback" not in stages
    assert stages["primary"].shown is True


def test_a_slow_answer_is_overtaken_by_the_fallback():
    """The real interview: the answer's provider thought for ~30s before its first word."""
    primary = FakeAnswerEngine(["Too late."], first_delay=5.0)
    fallback = FakeAnswerEngine(["Here is ", "the answer."])
    text, reason, stages, _ = run_ask(primary, fallback)

    assert (text, reason) == ("Here is the answer.", "stop")
    assert primary.aborted is True
    record = stages["fallback"]
    assert (record.shown, record.fallback_why, record.reason) == (True, "slow", "stop")
    assert record.text == "Here is the answer."
    assert record.first_token_at is not None
    # The answer's own request is on record as the one that lost, with nothing of it shown.
    own = stages["primary"]
    assert (own.shown, own.reason, own.text, own.first_token_at) == (False, "overtaken", "", None)


def test_an_answer_that_fails_before_speaking_falls_back_at_once():
    error = AnswerError("answer_upstream", "gemini returned 503 (model overloaded)", status=503)
    primary = FakeAnswerEngine(error=error)
    fallback = FakeAnswerEngine(["Recovered."])
    text, reason, stages, frames = run_ask(primary, fallback)

    assert (text, reason) == ("Recovered.", "stop")
    # The candidate is not told about a failure that cost them nothing.
    assert not [frame for frame in frames if frame.get("type") == "error"]
    own = stages["primary"]
    assert (own.reason, own.error_code) == ("error", "answer_upstream")
    assert own.error_message == "gemini returned 503 (model overloaded)"
    assert stages["fallback"].fallback_why == "error"


def test_an_answer_that_ends_with_nothing_falls_back():
    primary = FakeAnswerEngine([])
    fallback = FakeAnswerEngine(["Something to say."])
    text, reason, stages, _ = run_ask(primary, fallback)

    assert (text, reason) == ("Something to say.", "stop")
    assert stages["primary"].reason == "empty"
    assert stages["fallback"].fallback_why == "empty"


def test_the_answer_wins_when_it_speaks_before_the_fallback():
    primary = FakeAnswerEngine(["Mine."], first_delay=0.8)
    fallback = FakeAnswerEngine(["Fallback."], first_delay=5.0)
    text, reason, stages, _ = run_ask(primary, fallback)

    assert (text, reason) == ("Mine.", "stop")
    assert fallback.aborted is True
    assert stages["primary"].shown is True
    record = stages["fallback"]
    assert (record.shown, record.fallback_why, record.reason) == (False, "slow", "overtaken")


def test_a_failure_after_the_answer_started_is_not_papered_over():
    """Switching mid-answer would rewrite what the candidate is already saying."""
    error = AnswerError("answer_stalled", "gemini stopped sending mid-answer")
    primary = FakeAnswerEngine(["Half an ", "answer"], error=error, error_after=2)
    fallback = FakeAnswerEngine(["Fallback."])
    text, reason, stages, frames = run_ask(primary, fallback)

    assert (text, reason) == ("Half an answer", "stalled")
    assert fallback.calls == []
    assert [frame["code"] for frame in frames if frame.get("type") == "error"] == ["answer_stalled"]
    assert stages["primary"].error_message == "gemini stopped sending mid-answer"


def test_when_both_fail_the_candidate_is_told_about_both():
    primary = FakeAnswerEngine(error=AnswerError("answer_upstream", "gemini returned 503"))
    fallback = FakeAnswerEngine(error=AnswerError("answer_rate_limited", "groq rate limited"))
    text, reason, stages, frames = run_ask(primary, fallback)

    assert (text, reason) == ("", "error")
    errors = [frame for frame in frames if frame.get("type") == "error"]
    assert errors[0]["code"] == "answer_upstream"
    assert "gemini returned 503" in errors[0]["message"]
    assert "groq rate limited" in errors[0]["message"]
    assert stages["fallback"].error_code == "answer_rate_limited"
    assert stages["fallback"].shown is False


def test_without_a_fallback_an_error_is_still_recorded_in_full():
    error = AnswerError("answer_upstream", "gemini returned 503 (model overloaded)")
    text, reason, stages, _ = run_ask(FakeAnswerEngine(error=error), None)
    assert reason == "error"
    assert stages["primary"].error_message == "gemini returned 503 (model overloaded)"


# ---------------------------------------------------------------- the factory


def settings(**overrides) -> LlmSettings:
    return LlmSettings(
        **{
            "answer_provider": "gemini",
            "answer_model": "gemini-3.5-flash-lite",
            "answer_fallback_provider": "groq",
            "groq_api_keys": ["k1"],
            "gemini_api_keys": ["g1"],
            **overrides,
        }
    )


def test_the_factory_builds_a_distinct_fallback():
    engine = build_fallback_answer_engine(settings(answer_fallback_model="openai/gpt-oss-20b"))
    assert engine is not None
    assert engine.description == "groq:openai/gpt-oss-20b"


def test_the_factory_skips_a_fallback_identical_to_the_answer():
    same = settings(answer_provider="groq", answer_model="openai/gpt-oss-120b")
    assert build_fallback_answer_engine(same) is None


def test_the_factory_respects_off_and_missing_keys():
    assert build_fallback_answer_engine(settings(answer_fallback_provider="off")) is None
    assert build_fallback_answer_engine(settings(groq_api_keys=[])) is None


# ---------------------------------------------------------------- audio health


def test_the_connection_records_how_much_audio_arrived():
    persistence = FakePersistence(turns=[])
    with make_client(persistence=persistence) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            send_audio(ws, SOURCE_MIC, speech(1000))
            ws.send_json({"type": "flush"})
            next_of(ws, "final")
    audio = persistence.recorder.audio
    assert audio is not None and "mic" in audio
    assert audio["mic"]["frames"] > 0
    assert audio["mic"]["received_s"] > 0.9
    assert audio["mic"]["gaps"] == 0


def test_drain_answer_helper_still_works_with_a_fallback_engine_present():
    """The client sees one answer stream whichever provider wrote it."""
    primary = FakeAnswerEngine(["Only ", "this."])
    with make_client(answer_engine=primary, fallback_answer_engine=FakeAnswerEngine()) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            ask(ws)
            assert drain_answer(ws) == ("Only this.", "stop")


# ---------------------------------------------------------------- answers from the screen


def run_screen_ask(answer, screen_answer, *, fallback=None, with_screen=True):
    from conftest import FakeScreenEngine
    from test_stream import ask_with_screen, send_screen

    persistence = FakePersistence(turns=[])
    with make_client(
        answer_engine=answer,
        screen_answer_engine=screen_answer,
        fallback_answer_engine=fallback,
        screen_engine=FakeScreenEngine(),
        persistence=persistence,
        answer_fallback_after_s=AFTER_S,
    ) as client:
        with client.websocket_connect("/v1/stream") as ws:
            hello(ws)
            if with_screen:
                ask_with_screen(ws)
                send_screen(ws)
            else:
                ask(ws)
            text, reason = drain_answer(ws)
    stages = {stage.stage: stage for stage in persistence.recorder.asks[0].stages}
    return text, reason, stages


def test_a_screen_ask_is_written_by_the_screen_answer_engine_under_its_own_rules():
    from contracts import (
        ANSWER_BRIEF,
        NOTES_HEADING,
        OUTPUT_CONTRACT,
        SCREEN_ANSWER_OUTPUT_CONTRACT,
    )

    answer = FakeAnswerEngine(["normal"])
    screen_answer = FakeAnswerEngine(["from the screen"], description="groq:openai/gpt-oss-120b")
    text, reason, stages = run_screen_ask(answer, screen_answer)

    assert (text, reason) == ("from the screen", "stop")
    assert answer.calls == []
    # The brief, the profile notes, the screen-answer rules -- not the full answer's -- then
    # the transcript and the screen reading.
    prompt, transcript = screen_answer.calls[0]
    assert prompt.startswith(ANSWER_BRIEF)
    assert NOTES_HEADING in prompt
    assert prompt.endswith(SCREEN_ANSWER_OUTPUT_CONTRACT)
    assert OUTPUT_CONTRACT not in prompt
    assert transcript == "They: solve the problem on screen"
    assert screen_answer.screens[0]
    assert stages["primary"].model == "groq:openai/gpt-oss-120b"
    assert stages["primary"].system_prompt == prompt


def test_a_screen_ask_keeps_its_rules_without_a_screen_answer_engine():
    from contracts import SCREEN_ANSWER_OUTPUT_CONTRACT

    answer = FakeAnswerEngine(["normal"])
    text, _, _ = run_screen_ask(answer, None)
    assert text == "normal"
    assert answer.calls[0][0].endswith(SCREEN_ANSWER_OUTPUT_CONTRACT)


def test_an_ask_without_the_screen_uses_the_normal_answer():
    answer = FakeAnswerEngine(["normal"])
    screen_answer = FakeAnswerEngine(["from the screen"])
    text, _, _ = run_screen_ask(answer, screen_answer, with_screen=False)
    assert text == "normal"
    assert screen_answer.calls == []
    from contracts import OUTPUT_CONTRACT

    assert answer.calls[0][0].endswith(OUTPUT_CONTRACT)


def test_a_screen_ask_falls_back_to_the_normal_answer():
    error = AnswerError("answer_upstream", "groq returned 503")
    answer = FakeAnswerEngine(["normal answer"])
    screen_answer = FakeAnswerEngine(error=error)
    fallback = FakeAnswerEngine(["the fallback engine"])
    text, _, stages = run_screen_ask(answer, screen_answer, fallback=fallback)

    assert text == "normal answer"
    assert fallback.calls == []
    # The normal engine standing in for it writes under the same screen-answer rules.
    from contracts import SCREEN_ANSWER_OUTPUT_CONTRACT

    assert answer.calls[0][0].endswith(SCREEN_ANSWER_OUTPUT_CONTRACT)
    assert stages["fallback"].shown is True
    assert stages["primary"].error_message == "groq returned 503"


def test_the_screen_answer_factory_uses_the_120b_with_a_cap():
    from answers import build_screen_answer_engine

    engine = build_screen_answer_engine(settings())
    assert engine is not None
    assert engine.description == "groq:openai/gpt-oss-120b"
    assert engine._max_tokens == 1000
    assert engine._reasoning_effort == "low"


def test_the_defaults_are_flash_lite_with_a_120b_fallback():
    defaults = LlmSettings(gemini_api_keys=["g"], groq_api_keys=["k"])
    assert defaults.answer_provider_config()[2] == "gemini-3.5-flash-lite"
    assert defaults.answer_reasoning_effort == "low"
    assert defaults.answer_fallback_provider_config()[2] == "openai/gpt-oss-120b"
    assert defaults.answer_fallback_reasoning_effort == "low"


# ------------------------------------------------------------------ the fallback's size


#: About 10,000 characters of interview, the newest turn last.
LONG = "\n".join(f"They: question {i} " + "x" * 80 for i in range(100))


@pytest.fixture(autouse=True)
def _no_learned_sizes(monkeypatch):
    monkeypatch.setattr(session_module, "_FALLBACK_FITS", {})


def request_chars(engine, call: int = 0) -> int:
    system, transcript = engine.calls[call]
    return len(system) + len(user_turn(transcript, None, None, None))


def test_the_fallback_is_sent_a_transcript_trimmed_to_its_own_size():
    """Groq's free tier refuses any request over a minute's tokens; the answer's is not."""
    # How big the request is with no trimming, from a first ask.
    probe = FakeAnswerEngine(["x"])
    run_ask(probe, None, transcript=LONG)
    system = len(probe.calls[0][0])
    budget = system + 3000

    primary = FakeAnswerEngine(["Too late."], first_delay=5.0)
    fallback = FakeAnswerEngine(["From the fallback."])
    text, _, stages, _ = run_ask(
        primary, fallback, transcript=LONG, answer_fallback_max_request_chars=budget
    )
    assert text == "From the fallback."
    sent = fallback.calls[0][1]
    assert len(sent) < len(primary.calls[0][1]) == len(probe.calls[0][1])
    assert budget - 400 < request_chars(fallback) <= budget
    # The newest turns are the ones kept.
    assert sent.rstrip().endswith(LONG.rstrip()[-40:])


def SYSTEM_PROBE() -> str:  # noqa: N802
    """The system prompt an ask is sent under these tests' settings."""
    probe = FakeAnswerEngine(["x"])
    run_ask(probe, None, transcript=LONG)
    return probe.calls[0][0]


class RefusesLarge(FakeAnswerEngine):
    """Refuses any request over ``limit`` characters the way Groq does, in tokens (1 per 4)."""

    def __init__(self, limit_chars: int) -> None:
        super().__init__(["From the fallback."], description="groq:gpt-oss-120b")
        self.limit_chars = limit_chars

    def stream(self, *, system_prompt, transcript, **kwargs):
        size = len(system_prompt) + len(user_turn(transcript, None, None, None))
        if size > self.limit_chars:
            self.calls.append((system_prompt, transcript))
            message = (
                "groq says the request is too large for openai/gpt-oss-120b (Request too large "
                "for model `openai/gpt-oss-120b` on tokens per minute (TPM): "
                f"Limit {self.limit_chars // 4}, Requested {size // 4}, please reduce)"
            )

            async def refused():
                raise AnswerError("answer_too_large", message, status=413)
                yield ""

            return refused()
        return super().stream(system_prompt=system_prompt, transcript=transcript, **kwargs)


def test_a_fallback_refused_as_too_large_is_fitted_and_tried_once_more():
    primary = FakeAnswerEngine(["Too late."], first_delay=5.0)
    fallback = RefusesLarge(limit_chars=len(SYSTEM_PROBE()) + 8000)
    text, reason, stages, _ = run_ask(
        primary, fallback, transcript=LONG, answer_fallback_max_request_chars=0
    )
    assert (text, reason) == ("From the fallback.", "stop")
    assert len(fallback.calls) == 2
    assert request_chars(fallback, 1) <= fallback.limit_chars
    assert stages["fallback"].shown and stages["fallback"].error_code is None
    # Remembered: the next ask is sent the size that fits, first time.
    learned = session_module._FALLBACK_FITS["groq:gpt-oss-120b"]
    assert learned <= fallback.limit_chars

    fallback.calls.clear()
    run_ask(primary, fallback, transcript=LONG, answer_fallback_max_request_chars=0)
    assert len(fallback.calls) == 1


def test_a_refusal_that_cannot_be_fitted_is_reported_not_looped():
    primary = FakeAnswerEngine(["Too late."], first_delay=5.0)
    # Smaller than the system prompt and the question on their own.
    fallback = RefusesLarge(limit_chars=20)
    text, _, stages, _ = run_ask(
        primary, fallback, transcript=LONG, answer_fallback_max_request_chars=0
    )
    assert len(fallback.calls) == 1
    assert stages["fallback"].error_code == "answer_too_large"
    # The answer proper, slow as it was, is still the answer.
    assert text == "Too late."


def test_the_numbers_are_read_off_groqs_refusal():
    message = (
        "groq returned 413 (Request too large for model `openai/gpt-oss-120b` in organization "
        "`org_x` service tier `on_demand` on tokens per minute (TPM): Limit 8000, Requested "
        "8696, please reduce your m)"
    )
    assert too_large_numbers(message) == (8000, 8696)
    assert too_large_numbers("groq returned 413 (no numbers)") is None
