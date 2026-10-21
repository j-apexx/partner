"""The live LLM configuration: one immutable snapshot, swapped as a whole.

The answer settings can change while the server is up (see ``llm_config.py`` and
``routes/config.py``), and the engines freeze most of them in at construction. So "reload"
means building a new engine and putting it somewhere every subsequent ask will look -- which
raises three questions this module exists to answer.

**What does one ask read?** One snapshot, taken once in ``Session.on_ask`` and passed down the
ask path explicitly. Settings and engines travel *together* in :class:`LlmRuntime` so that an
ask cannot enforce a new timeout on an old engine, or stream from a new engine under the old
prompt sizes. An ask that is already running keeps the snapshot it started with, however many
times the configuration changes underneath it; the next keypress picks up the new one. That is
also why the snapshot is a parameter rather than something stashed on the session: a superseded
ask is cancelled, but cancellation is not instant, and a task that read ``self``'s current
snapshot at its next ``await`` would quietly straddle two configurations.

**When is an engine rebuilt?** Only when a setting it freezes in actually changed
(``ENGINE_FIELDS_*``), or when its provider's key pool was replaced. Everything else -- the
total timeouts, the delta flush window, the context sizes, ``answer_quick_can_finish`` -- is
read off ``settings`` while the ask runs, and swapping those costs nothing. A rebuild throws
away a warm TLS connection pool, which is a fifth of the latency budget for the next ask, so
it is worth not doing twice.

**What happens to the engine it replaces?** It may be mid-stream, and ``shutdown()`` closes the
connection pool underneath it. So a replaced engine is closed on a delay, bounded by the *old*
snapshot's own total timeout: every stream started under it is wrapped in
``asyncio.timeout(settings.answer_total_timeout_s)`` by ``Session``, so once that has elapsed
nothing can still be reading from it. The delay is cancelled, not waited out, at shutdown --
uvicorn allows ten seconds for a graceful stop and the default total timeout is 120, and the
turns lost to a hung teardown would be exactly the ones the close-time snapshot exists to save.

The key pools are the one thing here that is mutable and *shared*: they hold which keys are
cooling, which is live state rather than configuration, so a snapshot points at them instead of
containing them.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from answers import AnswerEngine, ScreenEngine, build_key_pools, screen_scale
from config import LlmSettings
from keypool import KeyHealth, KeyPool
from llm_config import (
    ENGINE_FIELDS_FALLBACK,
    ENGINE_FIELDS_PRIMARY,
    ENGINE_FIELDS_QUICK,
    ENGINE_FIELDS_SCREEN,
    ENGINE_FIELDS_SCREEN_ANSWER,
    LLM_OVERRIDABLE,
    describe,
    effective,
)
from meeting_protocol import MAX_SCREEN_IMAGES

logger = logging.getLogger(__name__)

#: Added to the retirement delay, to cover the gap between a stream's own deadline and the
#: task around it actually unwinding.
RETIRE_GRACE_S = 5.0

#: Builders, injected so this module needs nothing from ``app`` and a test can hand it engines
#: without a provider. Both degrade to ``None`` rather than raising -- see ``app.py``.
AnswerEngineBuilder = Callable[[LlmSettings, Mapping[str, KeyPool]], AnswerEngine | None]
QuickEngineBuilder = Callable[
    [LlmSettings, Mapping[str, KeyPool], AnswerEngine | None], AnswerEngine | None
]
ScreenEngineBuilder = Callable[[LlmSettings, Mapping[str, KeyPool]], ScreenEngine | None]
#: Takes the answer proper too: there is no fallback without an answer to fall back from.
FallbackEngineBuilder = Callable[
    [LlmSettings, Mapping[str, KeyPool], AnswerEngine | None], AnswerEngine | None
]


@dataclass(frozen=True, slots=True)
class LlmRuntime:
    """Everything one ask needs to know about how to answer, as of one instant."""

    #: The stored overrides over the defaults. Every `answer_*` read on the ask path comes
    #: from here; `app.state.settings` is the environment and holds none of these.
    settings: LlmSettings
    answer_engine: AnswerEngine | None
    quick_answer_engine: AnswerEngine | None
    #: Reads the screenshot an ask may come with. None when screen analysis is off, which
    #: costs the answer its screen text and nothing else.
    screen_engine: ScreenEngine | None = None
    #: Takes over from the answer proper when it is slow to start or fails before it says
    #: anything (see Session._stream_answer). None when the fallback is off.
    fallback_answer_engine: AnswerEngine | None = None
    #: Writes the answer to a screen ask, with the normal answer engine as its fallback. None
    #: means screen asks are answered by the normal engine.
    screen_answer_engine: AnswerEngine | None = None
    #: Per provider, shared with every other snapshot that has the same keys. Mutable by
    #: design: see the module docstring.
    pools: Mapping[str, KeyPool] = field(default_factory=dict)
    #: The stored override map this was built from. Read-only by convention.
    overrides: Mapping[str, Any] = field(default_factory=dict)
    #: 0 is "as built from the environment", so `/healthz` and the config API can say whether
    #: a database override has ever been applied.
    revision: int = 0

    @property
    def overridden(self) -> tuple[str, ...]:
        return tuple(sorted(self.overrides))

    def key_health(self) -> dict[str, tuple[KeyHealth, ...]]:
        """Per provider, every key's fingerprint and state. Behind the admin API only."""
        return {provider: pool.health() for provider, pool in self.pools.items()}

    def key_counts(self) -> dict[str, dict[str, int]]:
        """Per provider, how many keys are in rotation and how many are cooling. For
        ``/healthz``, which is unauthenticated, so counts and nothing else."""
        return {provider: pool.counts() for provider, pool in self.pools.items()}


class LlmRuntimeHolder:
    """Owns the current :class:`LlmRuntime` and the swap from one to the next."""

    def __init__(
        self,
        *,
        initial: LlmRuntime,
        #: The configuration this server starts on, which the stored row overrides field by
        #: field. In production this is `LlmSettings()` -- the code defaults -- so the row is
        #: the whole truth; a test injects one to establish a floor (an `answer_provider` of
        #: `off`, say) that no stored row can silently take away.
        baseline: LlmSettings | None = None,
        build_answer: AnswerEngineBuilder | None = None,
        build_quick: QuickEngineBuilder | None = None,
        #: Optional on its own: without it the screen engine is whatever `initial` had.
        build_screen: ScreenEngineBuilder | None = None,
        #: Optional too: without it the fallback engine is whatever `initial` had.
        build_fallback: FallbackEngineBuilder | None = None,
        #: Same shape: there is no screen answer without an answer engine.
        build_screen_answer: FallbackEngineBuilder | None = None,
        retire_grace_s: float = RETIRE_GRACE_S,
    ) -> None:
        self._current = initial
        #: Only the fields explicitly set on `baseline`, so an unset one still resolves to the
        #: default rather than being pinned to it.
        self._baseline: dict[str, Any] = (
            baseline.model_dump(exclude_unset=True) if baseline is not None else {}
        )
        self._build_answer = build_answer
        self._build_quick = build_quick
        self._build_screen = build_screen
        self._build_fallback = build_fallback
        self._build_screen_answer = build_screen_answer
        self._retire_grace_s = retire_grace_s
        #: Serialises `apply`, so two admins writing at once cannot interleave a half-built
        #: snapshot, and so a rebuild is never attempted twice over the same pools.
        self._lock = asyncio.Lock()
        #: Engines waiting to be closed, held here so `shutdown` can close them even if their
        #: timer has not fired. Task -> engine, cleared as each completes.
        self._retiring: dict[asyncio.Task, AnswerEngine | ScreenEngine] = {}

    @classmethod
    def fixed(
        cls,
        settings: LlmSettings,
        answer_engine: AnswerEngine | None = None,
        quick_answer_engine: AnswerEngine | None = None,
        screen_engine: ScreenEngine | None = None,
        fallback_answer_engine: AnswerEngine | None = None,
        screen_answer_engine: AnswerEngine | None = None,
    ) -> LlmRuntimeHolder:
        """A holder around engines nobody can rebuild.

        For an injected engine -- a fake in a test, or a `Session` constructed without a holder
        at all. `apply` still swaps the *settings*, because those are read per ask and a test
        has every right to change them, but the engines are left alone: they were handed in
        from outside and this has no way to make another one.
        """
        return cls(
            initial=LlmRuntime(
                settings=settings,
                answer_engine=answer_engine,
                quick_answer_engine=quick_answer_engine,
                screen_engine=screen_engine,
                fallback_answer_engine=fallback_answer_engine,
                screen_answer_engine=screen_answer_engine,
            ),
            baseline=settings,
        )

    def current(self) -> LlmRuntime:
        """The snapshot to answer the next ask from.

        One attribute read and no ``await``, deliberately: a caller cannot land between two
        halves of a change, so ``on_ask`` can stay synchronous.
        """
        return self._current

    async def apply(self, overrides: Mapping[str, Any], *, reason: str) -> LlmRuntime:
        """Install ``overrides`` over the defaults and return the new snapshot.

        Never raises: the builders degrade to ``None`` and a configuration that turns answers
        off is a configuration, not a failure. The caller has already decided what belongs in
        ``overrides`` -- strictly for a write, leniently for a stored row -- and
        ``effective`` validates whatever survives that.
        """
        async with self._lock:
            previous = self._current
            settings = effective({**self._baseline, **overrides})
            changed = _changed_fields(previous.settings, settings)

            if self._build_answer is None or self._build_quick is None:
                # Pinned: engines came from outside. Swap the settings and say so once, rather
                # than silently appearing to have rebuilt something.
                self._current = replace(
                    previous,
                    settings=settings,
                    overrides=dict(overrides),
                    revision=previous.revision + 1,
                )
                logger.debug("LLM config applied (%s) with injected engines: %s", reason, changed)
                return self._current

            pools = build_key_pools(settings, previous=previous.pools)
            answer_engine, quick_engine, retired = self._rebuild(previous, settings, pools, changed)
            screen_engine = self._rebuild_screen(previous, settings, pools, changed, retired)
            fallback_engine = self._rebuild_fallback(
                previous, settings, pools, changed, answer_engine, retired
            )
            screen_answer_engine = self._rebuild_screen_answer(
                previous, settings, pools, changed, answer_engine, retired
            )
            self._current = LlmRuntime(
                settings=settings,
                answer_engine=answer_engine,
                quick_answer_engine=quick_engine,
                screen_engine=screen_engine,
                fallback_answer_engine=fallback_engine,
                screen_answer_engine=screen_answer_engine,
                pools=pools,
                overrides=dict(overrides),
                revision=previous.revision + 1,
            )
            for engine, after in retired:
                self._retire(engine, after)
            # Whether an engine was *built*, which is not the same as whether one was retired:
            # the first apply of a server's life replaces nothing.
            rebuilt = (
                answer_engine is not previous.answer_engine
                or quick_engine is not previous.quick_answer_engine
                or screen_engine is not previous.screen_engine
                or fallback_engine is not previous.fallback_answer_engine
                or screen_answer_engine is not previous.screen_answer_engine
            )
            logger.info(
                "LLM config applied (%s): overrides %s; answers=%s, pre-answer=%s, screen=%s, "
                "fallback=%s, screen answers=%s%s",
                reason,
                describe(overrides),
                _described(answer_engine),
                _described(quick_engine),
                _described(screen_engine),
                _described(fallback_engine),
                _described(screen_answer_engine),
                "" if rebuilt else " (settings only, no engine rebuilt)",
            )
            return self._current

    def _rebuild(
        self,
        previous: LlmRuntime,
        settings: LlmSettings,
        pools: Mapping[str, KeyPool],
        changed: frozenset[str],
    ) -> tuple[
        AnswerEngine | None, AnswerEngine | None, list[tuple[AnswerEngine | ScreenEngine, float]]
    ]:
        """The new engine pair, and the engines it displaces with how long each is kept alive."""
        assert self._build_answer is not None and self._build_quick is not None
        retired: list[tuple[AnswerEngine | ScreenEngine, float]] = []

        # A pool is replaced when its provider's keys or cooldowns changed. The engine holds
        # the pool object, so it has to be rebuilt with it -- two pools for one provider would
        # be two disagreeing views of which keys are cooling.
        primary_pool_changed = _pool_changed(
            previous, pools, previous.settings.answer_provider, settings.answer_provider
        )
        if changed & ENGINE_FIELDS_PRIMARY or primary_pool_changed:
            answer_engine = self._build_answer(settings, pools)
            if previous.answer_engine is not None:
                retired.append((previous.answer_engine, previous.settings.answer_total_timeout_s))
        else:
            answer_engine = previous.answer_engine

        quick_pool_changed = _pool_changed(
            previous,
            pools,
            previous.settings.answer_quick_provider,
            settings.answer_quick_provider,
        )
        # The pre-answer is dropped when there is no answer behind it, so whether the primary
        # exists is an input to this stage even when none of its own settings moved.
        primary_presence_changed = (previous.answer_engine is None) != (answer_engine is None)
        if changed & ENGINE_FIELDS_QUICK or quick_pool_changed or primary_presence_changed:
            quick_engine = self._build_quick(settings, pools, answer_engine)
            if previous.quick_answer_engine is not None:
                retired.append(
                    (previous.quick_answer_engine, previous.settings.answer_quick_total_timeout_s)
                )
        else:
            quick_engine = previous.quick_answer_engine
        return answer_engine, quick_engine, retired

    def _rebuild_screen(
        self,
        previous: LlmRuntime,
        settings: LlmSettings,
        pools: Mapping[str, KeyPool],
        changed: frozenset[str],
        retired: list[tuple[AnswerEngine | ScreenEngine, float]],
    ) -> ScreenEngine | None:
        """The screen engine for the new snapshot, retiring the old one when it is replaced."""
        if self._build_screen is None:
            return previous.screen_engine
        pool_changed = _pool_changed(
            previous, pools, previous.settings.screen_provider, settings.screen_provider
        )
        if not (changed & ENGINE_FIELDS_SCREEN or pool_changed):
            return previous.screen_engine
        if previous.screen_engine is not None:
            # Long enough for the slowest read in flight: a full queue of screenshots.
            after = (
                previous.settings.screen_wait_s + previous.settings.screen_timeout_s
            ) * screen_scale(MAX_SCREEN_IMAGES)
            retired.append((previous.screen_engine, after))
        return self._build_screen(settings, pools)

    def _rebuild_fallback(
        self,
        previous: LlmRuntime,
        settings: LlmSettings,
        pools: Mapping[str, KeyPool],
        changed: frozenset[str],
        answer_engine: AnswerEngine | None,
        retired: list[tuple[AnswerEngine | ScreenEngine, float]],
    ) -> AnswerEngine | None:
        """The fallback engine for the new snapshot, retiring the old one when it is replaced."""
        if self._build_fallback is None:
            return previous.fallback_answer_engine
        pool_changed = _pool_changed(
            previous,
            pools,
            previous.settings.answer_fallback_provider,
            settings.answer_fallback_provider,
        )
        primary_presence_changed = (previous.answer_engine is None) != (answer_engine is None)
        if not (changed & ENGINE_FIELDS_FALLBACK or pool_changed or primary_presence_changed):
            return previous.fallback_answer_engine
        if previous.fallback_answer_engine is not None:
            retired.append(
                (previous.fallback_answer_engine, previous.settings.answer_total_timeout_s)
            )
        return self._build_fallback(settings, pools, answer_engine)

    def _rebuild_screen_answer(
        self,
        previous: LlmRuntime,
        settings: LlmSettings,
        pools: Mapping[str, KeyPool],
        changed: frozenset[str],
        answer_engine: AnswerEngine | None,
        retired: list[tuple[AnswerEngine | ScreenEngine, float]],
    ) -> AnswerEngine | None:
        """The screen-answer engine for the new snapshot, retiring the old one if replaced."""
        if self._build_screen_answer is None:
            return previous.screen_answer_engine
        pool_changed = _pool_changed(
            previous,
            pools,
            previous.settings.screen_answer_provider,
            settings.screen_answer_provider,
        )
        primary_presence_changed = (previous.answer_engine is None) != (answer_engine is None)
        if not (changed & ENGINE_FIELDS_SCREEN_ANSWER or pool_changed or primary_presence_changed):
            return previous.screen_answer_engine
        if previous.screen_answer_engine is not None:
            retired.append(
                (previous.screen_answer_engine, previous.settings.answer_total_timeout_s)
            )
        return self._build_screen_answer(settings, pools, answer_engine)

    def _retire(self, engine: AnswerEngine | ScreenEngine, after: float) -> None:
        task = asyncio.create_task(
            self._close_later(engine, after + self._retire_grace_s), name="retire-answer-engine"
        )
        self._retiring[task] = engine
        # `pop` with a default: `shutdown` may have cleared the dict already, and a callback
        # that raises is an unhandled exception in the event loop.
        task.add_done_callback(lambda done: self._retiring.pop(done, None))

    async def _close_later(self, engine: AnswerEngine | ScreenEngine, delay: float) -> None:
        await asyncio.sleep(delay)
        with contextlib.suppress(Exception):
            await engine.shutdown()

    async def shutdown(self) -> None:
        """Close every engine this holder has ever built, now.

        Cancels the retirement timers rather than awaiting them: at the default settings that
        would hold the process open for two minutes against uvicorn's ten-second grace, and
        whatever was still streaming is being torn down anyway. Each close is suppressed
        individually so one raising connection pool cannot leave another open.
        """
        pending = list(self._retiring)
        for task in pending:
            task.cancel()
        retired = list(self._retiring.values())
        for task in pending:
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        self._retiring.clear()
        run = self._current
        engines = (
            *retired,
            run.screen_engine,
            run.quick_answer_engine,
            run.fallback_answer_engine,
            run.screen_answer_engine,
            run.answer_engine,
        )
        for engine in engines:
            if engine is not None:
                with contextlib.suppress(Exception):
                    await engine.shutdown()


def _changed_fields(before: LlmSettings, after: LlmSettings) -> frozenset[str]:
    """Which settings differ, comparing the *resolved* values.

    So removing an override that happened to equal the default is correctly a change to
    nothing at all, and rebuilds nothing.
    """
    return frozenset(
        name for name in LLM_OVERRIDABLE if getattr(before, name) != getattr(after, name)
    )


def _pool_changed(
    previous: LlmRuntime,
    pools: Mapping[str, KeyPool],
    before_provider: str,
    after_provider: str,
) -> bool:
    """Whether this stage's pool object is not the one it was using.

    Identity, not equality: ``build_key_pools`` returns the *same* pool when a provider's keys
    and cooldowns are untouched, so this is false for every unrelated edit.
    """
    return pools.get(after_provider) is not previous.pools.get(before_provider)


def _described(engine: AnswerEngine | ScreenEngine | None) -> str:
    return engine.description if engine is not None else "off"
