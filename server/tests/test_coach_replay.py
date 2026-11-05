"""A coach replay goes through a real Session: same prompts, same stages, same verdict."""

from __future__ import annotations

import asyncio
import time

from conftest import FakeAnswerEngine
from test_session_config import holder

from answers import VERDICT_COMPLETE, VERDICT_MORE, compose_system_prompt
from coach.replay import replay_ask
from config import Settings
from contracts import ANSWER_BRIEF
from session import PromptContracts

CONTRACTS = PromptContracts(answer="Answer at length.", quick="Answer briefly.")
PROFILE = "Senior backend engineer, payments."
TRANSCRIPT = "They: Tell me about yourself.\nYou: Sure.\nThey: How would you scale a ledger?"


def settings() -> Settings:
    return Settings(_env_file=None, caption_engine="off")


async def test_a_replay_runs_both_stages_under_the_sets_contracts():
    primary = FakeAnswerEngine(["I'd shard ", "by merchant."], first_delay=0.02)
    quick = FakeAnswerEngine([f"{VERDICT_MORE}\nGood question."])
    llm = holder(
        [primary],
        quick=quick,
        answer_provider="groq",
        answer_quick_provider="groq",
        groq_api_keys=["k"],
    )
    deltas: list[tuple[str, str]] = []

    result = await replay_ask(
        llm,
        settings(),
        contracts=CONTRACTS,
        profile=PROFILE,
        transcript=TRANSCRIPT,
        on_delta=lambda stage, text: deltas.append((stage, text)),
    )

    assert result.error is None
    assert result.quick == "Good question."
    assert result.primary == "I'd shard by merchant."
    assert result.verdict is False and not result.quick_only
    assert result.spoken == "Good question.\n\nI'd shard by merchant."
    assert {stage for stage, _ in deltas} == {"quick", "primary"}
    # The prompts are the live ones, built from the set's contracts and the profile.
    assert primary.calls[0][0] == compose_system_prompt(
        PROFILE, "Answer at length.", brief=ANSWER_BRIEF
    )
    assert quick.calls[0][0] == compose_system_prompt(
        PROFILE, "Answer briefly.", brief=ANSWER_BRIEF
    )
    assert primary.calls[0][1].endswith("They: How would you scale a ledger?")


async def test_a_complete_verdict_ends_the_ask_on_the_bridge():
    primary = FakeAnswerEngine(["a long essay"], first_delay=0.2)
    quick = FakeAnswerEngine([f"{VERDICT_COMPLETE}\nI'm based in Berlin."])
    llm = holder(
        [primary],
        quick=quick,
        answer_provider="groq",
        answer_quick_provider="groq",
        groq_api_keys=["k"],
    )
    result = await replay_ask(
        llm, settings(), contracts=CONTRACTS, profile=PROFILE, transcript=TRANSCRIPT
    )
    assert result.verdict is True and result.quick_only
    assert result.spoken == "I'm based in Berlin."


async def test_a_failed_answer_is_reported_not_raised():
    engine = FakeAnswerEngine(error=RuntimeError("provider down"))
    llm = holder([engine], answer_provider="groq", groq_api_keys=["k"])
    result = await replay_ask(
        llm, settings(), contracts=CONTRACTS, profile=PROFILE, transcript=TRANSCRIPT
    )
    assert result.error
    assert result.spoken == ""


class TimedEngine(FakeAnswerEngine):
    """Notes when each of its answers started and ended."""

    def __init__(self, pieces) -> None:
        super().__init__(pieces, first_delay=0.02)
        self.spans: list[tuple[float, float]] = []

    def stream(self, **kwargs):
        inner = super().stream(**kwargs)

        async def timed():
            began = time.monotonic()
            try:
                async for piece in inner:
                    yield piece
            finally:
                self.spans.append((began, time.monotonic()))

        return timed()


async def test_between_stages_asks_the_answer_only_after_the_pre_answer():
    primary = TimedEngine(["I'd shard by merchant."])
    quick = TimedEngine([f"{VERDICT_MORE}\nGood question."])
    llm = holder(
        [primary],
        quick=quick,
        answer_provider="groq",
        answer_quick_provider="groq",
        groq_api_keys=["k"],
    )
    pauses: list[float] = []

    async def between() -> None:
        pauses.append(time.monotonic())
        await asyncio.sleep(0.05)

    result = await replay_ask(
        llm,
        settings(),
        contracts=CONTRACTS,
        profile=PROFILE,
        transcript=TRANSCRIPT,
        between_stages=between,
    )

    assert result.spoken == "Good question.\n\nI'd shard by merchant."
    [(_, quick_ended)] = quick.spans
    [(primary_began, _)] = primary.spans
    assert len(pauses) == 1 and quick_ended <= pauses[0]
    assert primary_began - quick_ended >= 0.045


async def test_between_stages_never_asks_the_answer_when_the_bridge_is_enough():
    primary = TimedEngine(["a long essay"])
    quick = TimedEngine([f"{VERDICT_COMPLETE}\nI'm based in Berlin."])
    llm = holder(
        [primary],
        quick=quick,
        answer_provider="groq",
        answer_quick_provider="groq",
        groq_api_keys=["k"],
    )
    pauses: list[float] = []

    async def between() -> None:
        pauses.append(time.monotonic())

    result = await replay_ask(
        llm,
        settings(),
        contracts=CONTRACTS,
        profile=PROFILE,
        transcript=TRANSCRIPT,
        between_stages=between,
    )

    assert result.quick_only and result.spoken == "I'm based in Berlin."
    assert pauses == [] and primary.calls == []
