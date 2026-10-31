from __future__ import annotations

import asyncio
import contextlib
import logging
import os
from collections.abc import AsyncIterator, Mapping

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError

from answers import (
    build_answer_engine,
    build_fallback_answer_engine,
    build_key_pools,
    build_quick_answer_engine,
    build_screen_answer_engine,
    build_screen_engine,
)
from auth import LoginThrottle
from backup import backup_loop
from captions import build_engine
from coach.overviews import OverviewJobs
from coach.registry import CoachRegistry
from config import ANSWER_PROVIDERS, LlmSettings, Settings
from keypool import KeyPool
from llm_config import LLM_OVERRIDABLE, describe, validate_stored
from rooms import RoomRegistry
from routes import (
    auth_router,
    coach_router,
    config_router,
    health_router,
    join_router,
    profiles_router,
    prompt_sets_router,
    sessions_router,
    stream_router,
    users_router,
)
from routes.config import validation_error_handler
from routes.dashboard import mount_dashboard
from runtime import LlmRuntime, LlmRuntimeHolder
from store.control import NULL_CONTROL
from store.persistence import NullPersistence
from transcriber import FasterWhisperTranscriber
from whisper_config import SwappableTranscriber, WhisperRuntime, WhisperSettings, from_env
from whisper_config import stored_overrides as whisper_overrides

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    *,
    #: The answer configuration this server starts on, before any stored row is read. Defaults
    #: to `LlmSettings()` -- the code defaults, which carry no API keys and so no answers.
    #: Injectable for the same reason the engines below are: a test needs to set these, and the
    #: environment cannot.
    llm_config: LlmSettings | None = None,
    transcriber: object | None = None,
    caption_engine: object | None = None,
    answer_engine: object | None = None,
    quick_answer_engine: object | None = None,
    screen_engine: object | None = None,
    fallback_answer_engine: object | None = None,
    screen_answer_engine: object | None = None,
    persistence: object | None = None,
) -> FastAPI:
    """Build the app.

    The engines are injectable so the protocol and session layers can be tested without
    loading a model or calling out to a provider. ``persistence`` is injectable for the same
    reason, and for one more: the interesting cases are a store that is slow, empty or broken,
    and none of those are convenient to arrange with a real database.
    """
    settings = settings or Settings()
    llm_config = llm_config or LlmSettings()
    _warn_about_llm_env_vars()

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Opens pools and probes the stores. Logs and degrades rather than raising: a database
        # that is down must not stop a server whose transcription is entirely local.
        await app.state.persistence.start()
        # Only now is there a control plane to adopt, and only now can a stored override be
        # read. Before this line the server is configured exactly as the environment says it
        # is, which is also where it stays if any of this fails.
        app.state.control = app.state.persistence.control
        # Before the model loads, so a Whisper model chosen in the dashboard is the one loaded
        # rather than loaded after the environment's.
        await _load_whisper_config(app)
        # Load up front rather than on the first connection: a cold install downloads
        # several hundred MB, and we would otherwise hang the first client.
        preload = asyncio.create_task(_preload(app), name="preload-model")
        await _load_llm_config(app)
        # And from here on, keep an eye on the row: see `_reload_loop`. Started after the first
        # read so the two cannot overlap, and before `yield` so it is running by the time any
        # client is served.
        reload_task = asyncio.create_task(_reload_loop(app), name="llm-config-reload")
        # Database backups to Mega, every MS_BACKUP_INTERVAL_S (`backup.py`). Its own process
        # per run, so a backup never stalls the event loop.
        backup_task = asyncio.create_task(backup_loop(settings), name="db-backup")
        # Housekeeping, and the only write this server makes without being asked. Suppressed
        # and unawaited-on-failure like everything else at startup: a database that cannot be
        # tidied is not a reason to refuse to transcribe.
        with contextlib.suppress(Exception):
            expired = await app.state.control.prune_expired_tokens()
            if expired:
                logger.info("pruned %d expired login token(s)", expired)
        # A coach run the last process was working on has no task any more. Marked so the
        # user sees it stopped, and can resume it from where its stored state got to.
        with contextlib.suppress(Exception):
            interrupted = await app.state.control.interrupt_coach_runs()
            if interrupted:
                logger.info("marked %d interview coach run(s) interrupted", interrupted)
        try:
            yield
        finally:
            # Guests are told the session ended, rather than seeing a dropped socket they would
            # keep trying to rejoin.
            app.state.rooms.end_all()
            preload.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await preload
            # Kills a backup in progress; the previous one on Mega is left as it was.
            backup_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await backup_task
            # Coach runs first: they write their state through the control plane and replay
            # through the answer engines, both of which go below.
            with contextlib.suppress(Exception):
                await app.state.coach.shutdown()
            with contextlib.suppress(Exception):
                await app.state.overviews.shutdown()
            # Before the stores go: it reads through the control plane.
            reload_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await reload_task
            with contextlib.suppress(Exception):
                await app.state.whisper.shutdown()
            if app.state.caption_engine is not None:
                app.state.caption_engine.shutdown()
            # Async, unlike the other two: these close httpx connection pools. The holder owns
            # every engine it has ever built -- including any waiting out a retirement delay
            # after a configuration change -- and closes each one suppressed individually, so
            # one raising pool cannot leave another open.
            with contextlib.suppress(Exception):
                await app.state.llm.shutdown()
            # Last, after the engines: a connection still closing is draining its final
            # snapshot through here, and tearing the pools down underneath it would lose
            # exactly the turns the close-time flush exists to save.
            with contextlib.suppress(Exception):
                await app.state.persistence.shutdown()

    app = FastAPI(title="Partner", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.ready = asyncio.Event()
    # Every session holds this handle; a Whisper change from the dashboard swaps the model
    # inside it (see `whisper_config.py`).
    app.state.transcriber = SwappableTranscriber(transcriber or _build_transcriber(settings))
    app.state.whisper = WhisperRuntime(
        base=from_env(settings),
        transcriber=app.state.transcriber,
        build=None if transcriber is not None else _whisper_builder(settings),
    )
    app.state.caption_engine = caption_engine or _build_caption_engine(settings)
    # The answer configuration, which comes from the database rather than the environment and
    # can change while the server is up. Everything downstream reads it through the holder;
    # `app.state.settings` is the environment and holds none of these settings at all.
    app.state.llm = _build_llm_runtime(
        llm_config,
        answer_engine,
        quick_answer_engine,
        screen_engine,
        fallback_answer_engine,
        screen_answer_engine,
    )
    app.state.persistence = persistence or _build_persistence(settings)
    #: Replaced in the lifespan by whatever the persistence layer opened. Until then -- and for
    #: good on a server with no database -- the admin API answers 503 and says why.
    app.state.control = NULL_CONTROL
    #: Per process, because `POST /v1/auth/login` is unauthenticated and argon2 is 50-100ms of
    #: CPU on the loop that also transcribes audio. See auth.LoginThrottle.
    app.state.login_throttle = LoginThrottle()
    #: The shared sessions guests can join (`rooms.py`). In memory, like the sessions they mirror.
    app.state.rooms = RoomRegistry()
    app.state.coach = CoachRegistry(app)
    #: Session overviews being written (`coach/overviews.py`).
    app.state.overviews = OverviewJobs(app)
    app.include_router(health_router)
    app.include_router(stream_router)
    app.include_router(join_router)
    app.include_router(auth_router)
    app.include_router(config_router)
    app.include_router(users_router)
    app.include_router(sessions_router)
    app.include_router(profiles_router)
    app.include_router(prompt_sets_router)
    app.include_router(coach_router)
    # So a 422 from the config API reads like every other error this server produces, and so
    # the usual mistake -- an environment-only setting -- says so. See the handler.
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    # Last, and that is a requirement rather than a preference: the dashboard's catch-all
    # route exists to answer *unknown* paths with the single-page app, and Starlette matches in
    # registration order, so anything mounted after it would be unreachable.
    if settings.dashboard_enabled():
        mount_dashboard(app, settings.dashboard_dir)
    return app


#: The environment variables that used to configure the answer path. They are read by nothing
#: now, and an operator with one of them still set would otherwise get silence -- the one
#: failure mode the config API is careful to avoid everywhere else.
_FORMER_LLM_ENV_VARS: tuple[str, ...] = tuple(
    [f"MS_{name.upper()}" for name in LLM_OVERRIDABLE]
    + [
        f"{prefix}{provider.upper()}_API_KEY{plural}"
        for provider in ANSWER_PROVIDERS
        for prefix in ("MS_", "")
        for plural in ("", "S")
    ]
)


def _warn_about_llm_env_vars() -> None:
    """Say so, loudly, when the environment still carries answer settings.

    These moved into the database (see ``LlmSettings``), and `extra="ignore"` means an
    ``MS_ANSWER_MODEL`` left in a `.env` is now read by nothing at all. Refusing to start would
    be worse -- an unrelated stale variable is not a reason to take transcription down -- but
    silence would be worst of all: the operator would be looking at a value the server has
    never seen.
    """
    present = [name for name in _FORMER_LLM_ENV_VARS if os.environ.get(name)]
    if not present:
        return
    logger.warning(
        "these environment variables no longer configure anything and are being ignored: %s. "
        "The answer settings and the provider keys live in the database now -- set them with "
        "PATCH /v1/config/llm and POST /v1/config/llm/keys/<provider>, and see "
        "`uv run python server/src/adduser.py` for the account that may.",
        ", ".join(present),
    )


def _build_transcriber(settings: Settings) -> FasterWhisperTranscriber:
    return FasterWhisperTranscriber(
        model_size=settings.whisper_model,
        device=settings.whisper_device,
        compute_type=settings.whisper_compute_type,
        cpu_threads=settings.whisper_cpu_threads,
        num_workers=settings.whisper_num_workers,
        download_root=settings.whisper_download_root,
        local_files_only=settings.whisper_local_files_only,
        beam_size=settings.beam_size,
        temperatures=settings.temperatures,
        without_timestamps=settings.without_timestamps,
    )


def _whisper_builder(settings: Settings):
    """Builds an unloaded transcriber from the Whisper settings an admin chose."""

    def build(whisper: WhisperSettings) -> FasterWhisperTranscriber:
        return _build_transcriber(settings.model_copy(update=whisper.model_dump()))

    return build


async def _load_whisper_config(app: FastAPI) -> None:
    """Apply the stored Whisper overrides at startup. Never raises; on failure the env applies."""
    control = app.state.control
    if not control.available:
        return
    try:
        async with asyncio.timeout(app.state.settings.db_connect_timeout_s):
            stored = await control.load_llm_config()
    except Exception:
        logger.exception("could not read the stored Whisper settings; the environment's apply")
        return
    overrides = whisper_overrides(stored.overrides) if stored else {}
    if overrides:
        app.state.whisper.prepare(overrides)
        logger.info("Whisper settings from the database: %s", overrides)


def _build_caption_engine(settings: Settings):
    """Pick the caption engine, degrading rather than failing.

    Captions are an enhancement: a missing model or a bad setting must not stop the server
    from producing transcripts.
    """
    engine = settings.caption_engine
    if engine == "streaming" and not settings.caption_model_available():
        logger.warning(
            "caption model not found at %s -- live captions are off. Download it with "
            "`python server/src/fetch_models.py`, or set MS_CAPTION_ENGINE=whisper.",
            settings.caption_model_path(),
        )
        return None

    def caption_transcriber() -> FasterWhisperTranscriber:
        return FasterWhisperTranscriber(
            model_size=settings.partial_model,
            device=settings.whisper_device,
            compute_type=settings.partial_compute_type,
            cpu_threads=settings.whisper_cpu_threads,
            num_workers=settings.whisper_num_workers,
            download_root=settings.whisper_download_root,
            local_files_only=settings.whisper_local_files_only,
            beam_size=1,
            temperatures=[0.0],
            without_timestamps=True,
        )

    try:
        return build_engine(settings, caption_transcriber)
    except Exception:
        logger.exception("could not build the caption engine; finals only")
        return None


def _build_llm_runtime(
    settings: LlmSettings,
    answer_engine: object | None,
    quick_answer_engine: object | None,
    screen_engine: object | None = None,
    fallback_answer_engine: object | None = None,
    screen_answer_engine: object | None = None,
) -> LlmRuntimeHolder:
    """The holder the whole server reads its answer configuration through.

    An injected engine pins it: a fake handed in by a test is not something this can build
    another of, so a later configuration change swaps the settings and leaves the engines
    alone (see ``LlmRuntimeHolder.fixed``). Otherwise the engines are built here from
    ``settings``, which at startup is the defaults -- the stored row is not read until the
    lifespan. That ordering is deliberate: ``create_app`` stays synchronous and database-free,
    and a server whose Postgres is unreachable is a server with no answer configuration, which
    is a state it has to be able to start in and report rather than refuse.
    """
    injected = (
        answer_engine,
        quick_answer_engine,
        screen_engine,
        fallback_answer_engine,
        screen_answer_engine,
    )
    if any(engine is not None for engine in injected):
        return LlmRuntimeHolder.fixed(settings, *injected)
    # One pool per provider, built here and handed to both stages, because sharing is the
    # point: two engines on the same provider must agree about which keys are cooling.
    pools = build_key_pools(settings)
    primary = _build_answer_engine(settings, pools)
    return LlmRuntimeHolder(
        initial=LlmRuntime(
            settings=settings,
            answer_engine=primary,
            quick_answer_engine=_build_quick_answer_engine(settings, pools, primary),
            screen_engine=_build_screen_engine(settings, pools),
            fallback_answer_engine=_build_fallback_answer_engine(settings, pools, primary),
            screen_answer_engine=_build_screen_answer_engine(settings, pools, primary),
            pools=pools,
        ),
        baseline=settings,
        build_answer=_build_answer_engine,
        build_quick=_build_quick_answer_engine,
        build_screen=_build_screen_engine,
        build_fallback=_build_fallback_answer_engine,
        build_screen_answer=_build_screen_answer_engine,
    )


def _build_answer_engine(settings: Settings, pools: Mapping[str, KeyPool]):
    """Pick the answer engine, degrading rather than failing.

    Nothing to preload: there is no model and a startup probe of the provider would only add
    a failure mode, so readiness is unaffected by this.
    """
    try:
        return build_answer_engine(settings, pools=pools)
    except Exception:
        logger.exception("could not build the answer engine; answers are off")
        return None


def _build_quick_answer_engine(
    settings: Settings, pools: Mapping[str, KeyPool], answer_engine: object | None
):
    """The pre-answer engine, degrading rather than failing -- twice over.

    Nothing about this stage may stop the server starting or stop answers working: a bad
    setting or a missing key here costs the bridge, not the answer. And a pre-answer with no
    answer behind it is not a configuration we serve -- the ask would be refused as
    `unavailable` anyway (see Session.on_ask) -- so drop it rather than hold an engine
    nothing can reach.
    """
    if answer_engine is None:
        if settings.quick_answers_enabled():
            logger.warning(
                "answer_quick_provider is set but there is no answer engine, so the "
                "pre-answer stage is off too."
            )
        return None
    try:
        return build_quick_answer_engine(settings, pools=pools)
    except Exception:
        logger.exception("could not build the pre-answer engine; answers stay single-stage")
        return None


def _build_fallback_answer_engine(
    settings: LlmSettings, pools: Mapping[str, KeyPool], answer_engine: object | None
):
    """The fallback answer engine, degrading rather than failing: without it a slow or failing
    answer provider is simply waited out, as before the fallback existed."""
    if answer_engine is None:
        return None
    try:
        return build_fallback_answer_engine(settings, pools=pools)
    except Exception:
        logger.exception("could not build the fallback answer engine; answers have no fallback")
        return None


def _build_screen_answer_engine(
    settings: LlmSettings, pools: Mapping[str, KeyPool], answer_engine: object | None
):
    """The screen-answer engine, degrading rather than failing: without it a screen ask is
    answered by the normal answer engine."""
    if answer_engine is None:
        return None
    try:
        return build_screen_answer_engine(settings, pools=pools)
    except Exception:
        logger.exception("could not build the screen-answer engine; screen asks use the answer")
        return None


def _build_screen_engine(settings: LlmSettings, pools: Mapping[str, KeyPool]):
    """The screen-analysis engine, degrading rather than failing: without it an answer is
    written from the transcript alone, exactly as before screenshots existed."""
    try:
        return build_screen_engine(settings, pools=pools)
    except Exception:
        logger.exception("could not build the screen engine; answers ignore the screen")
        return None


def _build_persistence(settings: Settings):
    """Pick the persistence backend, degrading rather than failing.

    Neither store configured is the default and means off: the server keeps no transcript, an
    ask answers from whatever the client sent, and every path behaves as it did before any of
    this existed. A `NullPersistence` rather than `None` so the call sites stay unconditional,
    and so "turned off" and "failed to build" are the same shape downstream.
    """
    if not (settings.persistence_enabled() or settings.transcript_store_enabled()):
        return NullPersistence()
    try:
        # Imported lazily: a server with no stores configured should not pay to import
        # SQLAlchemy and redis-py, and more importantly should not fail to start if one of
        # them is missing from the environment.
        from store.backend import build_persistence

        return build_persistence(settings)
    except Exception:
        logger.exception("could not build persistence; sessions and transcripts are not stored")
        return NullPersistence()


async def _read_stored_overrides(app: FastAPI) -> tuple[dict, bool]:
    """``(overrides, read it)`` from the stored row. Bounded, and never raises.

    The second element is the one that matters: a failed read is *not* an empty override map.
    Treating the two the same would mean a database hiccup silently reconfigures a running
    server back to the defaults -- which, since the keys live in that row, means answers stop
    mid-interview. So the caller is told whether to believe the first element at all.

    Bounded by ``MS_DB_CONNECT_TIMEOUT_S`` because both callers are places nothing may hang:
    startup, ahead of the first client, and a background tick.
    """
    control = app.state.control
    if not control.available:
        return {}, False
    try:
        async with asyncio.timeout(app.state.settings.db_connect_timeout_s):
            stored = await control.load_llm_config()
    except Exception:
        logger.exception("could not read the stored LLM configuration")
        return {}, False

    if stored is None:
        # A genuine answer, not a failure: there is no row, so the defaults are the
        # configuration. An out-of-band DELETE has to be able to say this.
        return {}, True
    overrides, dropped = validate_stored(stored.merged())
    if dropped:
        logger.warning(
            "ignoring stored LLM settings this build does not accept: %s", ", ".join(dropped)
        )
    return overrides, True


async def _load_llm_config(app: FastAPI) -> None:
    """Apply the stored answer configuration at startup. Never raises, never hangs.

    On any failure the defaults stay in force -- the same outcome as having no database at all
    -- and the log line says which it was, because "my override is not applied" is otherwise
    unanswerable. The reload loop below is what recovers from a database that was merely slow.
    """
    settings: Settings = app.state.settings
    control = app.state.control
    if settings.persistence_enabled() and not control.available:
        # Configured but unusable: unmigrated, or down at the moment we looked.
        logger.warning(
            "the LLM configuration in the database could not be read (%s), so this server is "
            "running on the defaults -- no provider keys, and so no answers.",
            control.unavailable_reason,
        )
        return

    overrides, ok = await _read_stored_overrides(app)
    if not ok:
        logger.warning("the stored LLM configuration could not be read; the defaults apply")
        return
    if not overrides:
        if control.available:
            logger.info(
                "LLM config: nothing stored yet, so the defaults apply -- which means no "
                "provider keys and no answers. Add one with POST /v1/config/llm/keys/<provider>."
            )
        return
    try:
        await app.state.llm.apply(overrides, reason="startup")
    except Exception:
        logger.exception("could not apply the stored LLM configuration; the defaults apply")
        return
    logger.info(
        "LLM config: %d setting(s) from the database: %s",
        len(overrides),
        describe(overrides),
    )


async def reload_llm_config(app: FastAPI) -> bool:
    """One tick of the reload loop: re-read the row, and apply it only if it changed.

    Returns whether anything was applied, which is what the tests assert on.

    "Only if it changed" is the whole of the design. The comparison is against the override map
    currently in force, so an unchanged row costs one indexed SELECT and nothing else: no log
    line, no revision, no engine rebuilt, and -- the one that would actually hurt -- no key
    pool thrown away, which would lose which keys are cooling and send the next ask straight
    back at a rate-limited one.
    """
    overrides, ok = await _read_stored_overrides(app)
    if not ok:
        return False
    if overrides == dict(app.state.llm.current().overrides):
        return False
    try:
        await app.state.llm.apply(overrides, reason="reload")
    except Exception:
        logger.exception("could not apply the reloaded LLM configuration; the previous one stands")
        return False
    return True


async def _reload_loop(app: FastAPI) -> None:
    """Re-read the stored configuration every ``MS_LLM_CONFIG_RELOAD_INTERVAL_S``.

    This server applies its own writes immediately, so the loop exists for the changes it did
    not make: a row edited in psql, a second deployment pointed at the same database, or a
    configuration restored from a backup. It is also what makes a database that was unreachable
    *at the moment of the read* recoverable without a restart.

    Sleeps first, because startup has just read the row.
    """
    interval = app.state.settings.llm_config_reload_interval_s
    if interval <= 0:
        logger.info("LLM config reload is off; the stored row was read once at startup")
        return
    while True:
        await asyncio.sleep(interval)
        # Nothing here may escape: this task has to outlive every transient failure, because
        # the alternative is a server that silently stops noticing configuration changes.
        with contextlib.suppress(Exception):
            await reload_llm_config(app)


async def _preload(app: FastAPI) -> None:
    try:
        await app.state.transcriber.load_async()
    except Exception as exc:
        whisper: WhisperRuntime = app.state.whisper
        if whisper.active == whisper.base:
            raise
        # The model chosen in the dashboard will not load. Fall back to the environment's, so
        # a bad setting cannot keep the server from transcribing; the dashboard shows why.
        logger.exception("the stored Whisper settings would not load; using the environment's")
        app.state.transcriber.inner = _build_transcriber(app.state.settings)
        whisper.active = whisper.base
        whisper.error = f"{type(exc).__name__}: {exc}"
        await app.state.transcriber.load_async()
    # Ready as soon as the transcription model is up. Captions are an enhancement: waiting
    # for them would delay every client, and failing on them would take down a server that
    # is perfectly capable of producing transcripts.
    app.state.ready.set()
    logger.info("server ready")

    engine = app.state.caption_engine
    if engine is not None:
        try:
            await engine.load_async()
            logger.info("live captions ready: %s", engine.description)
        except Exception:
            logger.exception("caption engine failed to load; falling back to finals only")
            app.state.caption_engine = None


def app_factory() -> FastAPI:
    """Entry point for ``uvicorn --factory --app-dir src app:app_factory``."""
    return create_app()
