"""The live configuration holder: what a change rebuilds, and what happens to what it replaces.

No database and no provider. The engines here are counters: what matters is *which* object a
snapshot points at, and whether the one it displaced was closed at the right moment.
"""

from __future__ import annotations

import asyncio

from config import LlmSettings
from keypool import KeyPool
from runtime import LlmRuntime, LlmRuntimeHolder


class FakeEngine:
    """An engine that only records whether it was closed, and when."""

    instances: list[FakeEngine] = []

    def __init__(
        self, settings: LlmSettings, pools: dict[str, KeyPool], stage: str = "answer"
    ) -> None:
        self.stage = stage
        self.model = getattr(settings, f"{stage}_model", "") or "default-model"
        self.pool = pools.get(getattr(settings, f"{stage}_provider"))
        self.closed = False
        FakeEngine.instances.append(self)

    @property
    def description(self) -> str:
        return f"fake:{self.model}"

    def stream(self, **kwargs):  # pragma: no cover - never called here
        raise AssertionError("not used")

    async def shutdown(self) -> None:
        self.closed = True


def build_answer(settings: LlmSettings, pools) -> FakeEngine | None:
    if settings.answer_provider == "off" or not settings.provider_api_keys(
        settings.answer_provider
    ):
        return None
    return FakeEngine(settings, pools, "answer")


def build_quick(settings: LlmSettings, pools, answer_engine) -> FakeEngine | None:
    if answer_engine is None or settings.answer_quick_provider == "off":
        return None
    if not settings.provider_api_keys(settings.answer_quick_provider):
        return None
    return FakeEngine(settings, pools, "answer_quick")


def holder(retire_grace_s: float = 0.0, **overrides) -> LlmRuntimeHolder:
    settings = LlmSettings(
        **{
            "answer_provider": "groq",
            "answer_quick_provider": "groq",
            "groq_api_keys": ["k1"],
            # Small, so a retirement delay in a test is the test's own wait and not a real one.
            "answer_total_timeout_s": 0.01,
            "answer_quick_total_timeout_s": 0.01,
            **overrides,
        },
    )
    from answers import build_key_pools

    pools = build_key_pools(settings)
    primary = build_answer(settings, pools)
    initial = LlmRuntime(
        settings=settings,
        answer_engine=primary,
        quick_answer_engine=build_quick(settings, pools, primary),
        pools=pools,
    )
    return LlmRuntimeHolder(
        initial=initial,
        baseline=settings,
        build_answer=build_answer,
        build_quick=build_quick,
        retire_grace_s=retire_grace_s,
    )


# ---------------------------------------------------------------- what a change rebuilds


async def test_an_ask_path_setting_swaps_without_touching_the_engines():
    """A rebuild throws away a warm TLS pool, which is a fifth of the next ask's latency
    budget. These settings are read while the ask runs, so there is nothing to rebuild."""
    h = holder()
    before = h.current()
    after = await h.apply({"answer_delta_flush_ms": 200}, reason="test")

    assert after.answer_engine is before.answer_engine
    assert after.quick_answer_engine is before.quick_answer_engine
    assert after.settings.answer_delta_flush_ms == 200
    assert before.answer_engine.closed is False
    await h.shutdown()


async def test_a_model_change_rebuilds_that_stage_only():
    h = holder()
    before = h.current()
    after = await h.apply({"answer_model": "new/model"}, reason="test")

    assert after.answer_engine is not before.answer_engine
    assert after.answer_engine.model == "new/model"
    # The bridge was not touched: its own settings did not move.
    assert after.quick_answer_engine is before.quick_answer_engine
    await h.shutdown()


async def test_a_quick_setting_rebuilds_only_the_bridge():
    h = holder()
    before = h.current()
    after = await h.apply({"answer_quick_temperature": 0.9}, reason="test")

    assert after.quick_answer_engine is not before.quick_answer_engine
    assert after.answer_engine is before.answer_engine
    await h.shutdown()


async def test_turning_answers_off_drops_both_stages():
    """The pre-answer is never served without an answer behind it, so it goes too."""
    h = holder()
    after = await h.apply({"answer_provider": "off"}, reason="test")
    assert after.answer_engine is None
    assert after.quick_answer_engine is None
    await h.shutdown()


async def test_turning_answers_back_on_restores_the_bridge():
    """The bridge's own settings never moved, but whether it exists depends on the primary."""
    h = holder(answer_provider="off")
    assert h.current().answer_engine is None
    after = await h.apply({"answer_provider": "groq"}, reason="test")
    assert after.answer_engine is not None
    assert after.quick_answer_engine is not None
    await h.shutdown()


async def test_a_rotated_key_rebuilds_both_engines_and_the_pool():
    """A key that has been revoked must not stay live inside an engine."""
    h = holder()
    before = h.current()
    after = await h.apply({"groq_api_keys": ["k2", "k3"]}, reason="test")

    assert after.answer_engine is not before.answer_engine
    assert after.quick_answer_engine is not before.quick_answer_engine
    assert after.pools["groq"] is not before.pools["groq"]
    assert after.pools["groq"].keys == ("k2", "k3")
    # And both stages still share one view of the new pool.
    assert after.answer_engine.pool is after.quick_answer_engine.pool
    await h.shutdown()


async def test_an_unrelated_change_keeps_the_pool_and_its_cooldowns():
    """Otherwise editing a timeout would forget which keys are rate limited, and the next ask
    would walk straight back into the limit."""
    h = holder(groq_api_keys=["k1", "k2"])
    pool = h.current().pools["groq"]
    pool.report_failure(pool.acquire(), "answer_rate_limited")
    assert pool.counts() == {"ok": 1, "cooling": 1}

    after = await h.apply({"answer_model": "new/model"}, reason="test")
    assert after.pools["groq"] is pool
    assert after.pools["groq"].counts() == {"ok": 1, "cooling": 1}
    await h.shutdown()


async def test_adding_a_key_carries_the_cooldowns_over():
    h = holder(groq_api_keys=["k1", "k2"])
    pool = h.current().pools["groq"]
    limited = pool.acquire()
    pool.report_failure(limited, "answer_rate_limited")

    after = await h.apply({"groq_api_keys": ["k1", "k2", "k3"]}, reason="test")
    health = {k.fingerprint: k.state for k in after.pools["groq"].health()}
    assert health[limited.fingerprint] == "rate_limited"
    assert sorted(health.values()) == ["ok", "ok", "rate_limited"]
    await h.shutdown()


async def test_retuning_a_cooldown_rebuilds_the_pool_but_keeps_health():
    h = holder(groq_api_keys=["k1", "k2"])
    pool = h.current().pools["groq"]
    limited = pool.acquire()
    pool.report_failure(limited, "answer_rate_limited")

    after = await h.apply({"answer_key_rate_limit_cooldown_s": 90.0}, reason="test")
    assert after.pools["groq"] is not pool
    assert after.pools["groq"].cooldowns["rate_limited"] == 90.0
    health = {k.fingerprint: k.state for k in after.pools["groq"].health()}
    assert health[limited.fingerprint] == "rate_limited"
    await h.shutdown()


# ---------------------------------------------------------------- snapshots


async def test_current_is_stable_until_apply_returns():
    """What `on_ask` depends on: a reader cannot land between two halves of a change."""
    h = holder()
    before = h.current()
    assert h.current() is before
    after = await h.apply({"answer_model": "new/model"}, reason="test")
    assert h.current() is after
    assert before.settings.answer_model != after.settings.answer_model
    await h.shutdown()


async def test_concurrent_applies_serialise():
    h = holder()
    results = await asyncio.gather(
        h.apply({"answer_model": "a"}, reason="one"),
        h.apply({"answer_model": "b"}, reason="two"),
    )
    assert {r.revision for r in results} == {1, 2}
    # The last one in is the one a subsequent ask sees.
    assert h.current() is results[-1] or h.current() is results[0]
    assert h.current().revision == 2
    await h.shutdown()


async def test_clearing_every_override_returns_to_the_environment():
    h = holder()
    env_model = h.current().settings.answer_model
    await h.apply({"answer_model": "from-db"}, reason="test")
    restored = await h.apply({}, reason="test")
    assert restored.settings.answer_model == env_model
    assert restored.overridden == ()
    await h.shutdown()


async def test_an_override_that_matches_the_environment_rebuilds_nothing():
    h = holder(answer_model="same/model")
    before = h.current()
    after = await h.apply({"answer_model": "same/model"}, reason="test")
    assert after.answer_engine is before.answer_engine
    assert after.overridden == ("answer_model",)
    await h.shutdown()


# ---------------------------------------------------------------- retirement


async def test_a_replaced_engine_is_not_closed_immediately():
    """It may be mid-stream, and closing it would drop the connection under an answer the
    candidate is already reading."""
    h = holder(answer_total_timeout_s=30.0, retire_grace_s=30.0)
    before = h.current()
    await h.apply({"answer_model": "new/model"}, reason="test")
    assert before.answer_engine.closed is False
    await h.shutdown()


async def test_a_replaced_engine_is_closed_once_its_streams_cannot_outlive_it():
    h = holder(answer_total_timeout_s=0.01, answer_quick_total_timeout_s=0.01)
    before = h.current()
    await h.apply({"groq_api_keys": ["k2"]}, reason="test")

    for _ in range(50):
        if before.answer_engine.closed and before.quick_answer_engine.closed:
            break
        await asyncio.sleep(0.01)
    assert before.answer_engine.closed is True
    assert before.quick_answer_engine.closed is True
    await h.shutdown()


async def test_shutdown_closes_everything_without_waiting_out_the_timers():
    """The regression guard: awaiting a retirement would hold the process open for the whole
    total timeout -- 120s by default -- against uvicorn's 10s grace, and the turns lost would be
    exactly the ones the close-time snapshot exists to save."""
    h = holder(answer_total_timeout_s=600.0, retire_grace_s=600.0)
    first = h.current()
    await h.apply({"answer_model": "second"}, reason="test")
    second = h.current()

    await asyncio.wait_for(h.shutdown(), timeout=1.0)
    assert first.answer_engine.closed is True
    assert first.quick_answer_engine.closed is True
    assert second.answer_engine.closed is True
    assert second.quick_answer_engine.closed is True


async def test_shutdown_is_safe_with_nothing_configured():
    h = holder(answer_provider="off", answer_quick_provider="off")
    assert h.current().answer_engine is None
    await h.shutdown()


# ---------------------------------------------------------------- injected engines


async def test_a_fixed_holder_swaps_settings_and_keeps_the_engines():
    """`create_app(answer_engine=...)` and a `Session` built without a holder: the engines came
    from outside, so nothing here can build another one -- but the ask-path settings still
    have to move, or a test could not change them."""
    settings = LlmSettings(answer_provider="off")
    injected = FakeEngine(settings, {}, "answer")
    h = LlmRuntimeHolder.fixed(settings, injected, None)

    after = await h.apply({"answer_total_timeout_s": 1.5}, reason="test")
    assert after.answer_engine is injected
    assert after.settings.answer_total_timeout_s == 1.5
    assert injected.closed is False

    await h.shutdown()
    assert injected.closed is True


async def test_key_health_and_counts_come_off_the_snapshot():
    h = holder(groq_api_keys=["k1", "k2"])
    run = h.current()
    assert run.key_counts() == {"groq": {"ok": 2, "cooling": 0}}

    pool = run.pools["groq"]
    pool.report_failure(pool.acquire(), "answer_auth")
    assert run.key_counts() == {"groq": {"ok": 1, "cooling": 1}}
    states = [k.state for k in run.key_health()["groq"]]
    assert sorted(states) == ["ok", "rejected"]
    # Fingerprints, never the keys themselves.
    assert "k1" not in str(run.key_health())
    await h.shutdown()


# ---------------------------------------------------------------- the screen engine


def build_screen(settings: LlmSettings, pools) -> FakeEngine | None:
    if settings.screen_provider == "off" or not settings.provider_api_keys(
        settings.screen_provider
    ):
        return None
    return FakeEngine(settings, pools, "screen")


def screen_holder(**overrides) -> LlmRuntimeHolder:
    from answers import build_key_pools

    settings = LlmSettings(
        **{
            "answer_provider": "groq",
            "answer_quick_provider": "off",
            "screen_provider": "groq",
            "groq_api_keys": ["k1"],
            "answer_total_timeout_s": 0.01,
            "screen_wait_s": 0.0,
            "screen_timeout_s": 0.01,
            **overrides,
        },
    )
    pools = build_key_pools(settings)
    return LlmRuntimeHolder(
        initial=LlmRuntime(
            settings=settings,
            answer_engine=build_answer(settings, pools),
            quick_answer_engine=None,
            screen_engine=build_screen(settings, pools),
            pools=pools,
        ),
        baseline=settings,
        build_answer=build_answer,
        build_quick=build_quick,
        build_screen=build_screen,
        retire_grace_s=0.0,
    )


async def test_a_screen_setting_rebuilds_only_the_screen_engine():
    h = screen_holder()
    before = h.current()
    after = await h.apply({"screen_model": "vision/model"}, reason="test")

    assert after.screen_engine is not before.screen_engine
    assert after.screen_engine.model == "vision/model"
    assert after.answer_engine is before.answer_engine
    await asyncio.sleep(0.05)
    assert before.screen_engine.closed is True
    await h.shutdown()


async def test_an_answer_setting_leaves_the_screen_engine_alone():
    h = screen_holder()
    before = h.current()
    after = await h.apply({"answer_model": "new/model"}, reason="test")
    assert after.screen_engine is before.screen_engine
    # Read per ask, so nothing to rebuild either.
    after = await h.apply({"answer_model": "new/model", "screen_wait_s": 1.0}, reason="test")
    assert after.screen_engine is before.screen_engine
    await h.shutdown()


async def test_turning_screen_analysis_off_drops_the_engine_and_shutdown_closes_it():
    h = screen_holder()
    engine = h.current().screen_engine
    after = await h.apply({"screen_provider": "off"}, reason="test")
    assert after.screen_engine is None
    await h.shutdown()
    assert engine.closed is True


# ---------------------------------------------------------------- the fallback answer


def build_fallback(settings: LlmSettings, pools, answer_engine) -> FakeEngine | None:
    if answer_engine is None or settings.answer_fallback_provider == "off":
        return None
    if not settings.answer_fallback_is_distinct():
        return None
    return FakeEngine(settings, pools, "answer_fallback")


def fallback_holder(**overrides) -> LlmRuntimeHolder:
    from answers import build_key_pools

    settings = LlmSettings(
        **{
            "answer_provider": "gemini",
            "answer_quick_provider": "off",
            "answer_fallback_provider": "groq",
            "groq_api_keys": ["k1"],
            "gemini_api_keys": ["g1"],
            "answer_total_timeout_s": 0.01,
            **overrides,
        },
    )
    pools = build_key_pools(settings)
    primary = build_answer(settings, pools)
    return LlmRuntimeHolder(
        initial=LlmRuntime(
            settings=settings,
            answer_engine=primary,
            quick_answer_engine=None,
            fallback_answer_engine=build_fallback(settings, pools, primary),
            pools=pools,
        ),
        baseline=settings,
        build_answer=build_answer,
        build_quick=build_quick,
        build_fallback=build_fallback,
        retire_grace_s=0.0,
    )


async def test_a_fallback_setting_rebuilds_only_the_fallback():
    h = fallback_holder()
    before = h.current()
    after = await h.apply({"answer_fallback_model": "fast/model"}, reason="test")

    assert after.fallback_answer_engine is not before.fallback_answer_engine
    assert after.fallback_answer_engine.model == "fast/model"
    assert after.answer_engine is before.answer_engine
    await asyncio.sleep(0.05)
    assert before.fallback_answer_engine.closed is True
    await h.shutdown()


async def test_a_fallback_that_matches_the_answer_is_dropped():
    """Falling back to the same provider and model would only repeat the slow request."""
    h = fallback_holder()
    after = await h.apply({"answer_provider": "groq"}, reason="test")
    assert after.answer_engine is not None
    assert after.fallback_answer_engine is None
    await h.shutdown()


async def test_turning_answers_off_drops_the_fallback_and_shutdown_closes_it():
    h = fallback_holder()
    engine = h.current().fallback_answer_engine
    after = await h.apply({"answer_provider": "off"}, reason="test")
    assert after.fallback_answer_engine is None
    await h.shutdown()
    assert engine.closed is True


# ---------------------------------------------------------------- the screen-answer engine


def build_screen_answer(settings: LlmSettings, pools, answer_engine) -> FakeEngine | None:
    if answer_engine is None or settings.screen_answer_provider == "off":
        return None
    if not settings.screen_answer_is_distinct():
        return None
    return FakeEngine(settings, pools, "screen_answer")


def screen_answer_holder(**overrides) -> LlmRuntimeHolder:
    from answers import build_key_pools

    settings = LlmSettings(
        **{
            "answer_provider": "gemini",
            "answer_quick_provider": "off",
            "answer_fallback_provider": "off",
            "screen_answer_provider": "groq",
            "groq_api_keys": ["k1"],
            "gemini_api_keys": ["g1"],
            "answer_total_timeout_s": 0.01,
            **overrides,
        },
    )
    pools = build_key_pools(settings)
    primary = build_answer(settings, pools)
    return LlmRuntimeHolder(
        initial=LlmRuntime(
            settings=settings,
            answer_engine=primary,
            quick_answer_engine=None,
            screen_answer_engine=build_screen_answer(settings, pools, primary),
            pools=pools,
        ),
        baseline=settings,
        build_answer=build_answer,
        build_quick=build_quick,
        build_screen_answer=build_screen_answer,
        retire_grace_s=0.0,
    )


async def test_a_screen_answer_setting_rebuilds_only_the_screen_answer_engine():
    h = screen_answer_holder()
    before = h.current()
    after = await h.apply({"screen_answer_max_tokens": 800}, reason="test")

    assert after.screen_answer_engine is not before.screen_answer_engine
    assert after.answer_engine is before.answer_engine
    await asyncio.sleep(0.05)
    assert before.screen_answer_engine.closed is True
    await h.shutdown()


async def test_an_unrelated_setting_keeps_the_screen_answer_engine():
    h = screen_answer_holder()
    before = h.current()
    after = await h.apply({"answer_quick_context_chars": 1234}, reason="test")
    assert after.screen_answer_engine is before.screen_answer_engine
    await h.shutdown()


async def test_turning_answers_off_drops_the_screen_answer_engine_and_shutdown_closes_it():
    h = screen_answer_holder()
    engine = h.current().screen_answer_engine
    after = await h.apply({"answer_provider": "off"}, reason="test")
    assert after.screen_answer_engine is None
    await h.shutdown()
    assert engine.closed is True
