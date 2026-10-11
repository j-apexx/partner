from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator

from fastapi import FastAPI

from answers import build_answer_engine, build_quick_answer_engine
from captions import build_engine
from config import Settings
from routes import health_router, stream_router
from store.persistence import NullPersistence
from transcriber import FasterWhisperTranscriber

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    *,
    transcriber: object | None = None,
    caption_engine: object | None = None,
    answer_engine: object | None = None,
    quick_answer_engine: object | None = None,
    persistence: object | None = None,
) -> FastAPI:
    """Build the app.

    The engines are injectable so the protocol and session layers can be tested without
    loading a model or calling out to a provider. ``persistence`` is injectable for the same
    reason, and for one more: the interesting cases are a store that is slow, empty or broken,
    and none of those are convenient to arrange with a real database.
    """
    settings = settings or Settings()

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Load up front rather than on the first connection: a cold install downloads
        # several hundred MB, and we would otherwise hang the first client.
        preload = asyncio.create_task(_preload(app), name="preload-model")
        # Opens pools and probes the stores. Logs and degrades rather than raising: a database
        # that is down must not stop a server whose transcription is entirely local.
        await app.state.persistence.start()
        try:
            yield
        finally:
            preload.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await preload
            app.state.transcriber.shutdown()
            if app.state.caption_engine is not None:
                app.state.caption_engine.shutdown()
            # Async, unlike the other two: these close httpx connection pools. Suppressed
            # individually so one raising engine cannot leave the other's pool open.
            for engine in (app.state.quick_answer_engine, app.state.answer_engine):
                if engine is not None:
                    with contextlib.suppress(Exception):
                        await engine.shutdown()
            # Last, after the engines: a connection still closing is draining its final
            # snapshot through here, and tearing the pools down underneath it would lose
            # exactly the turns the close-time flush exists to save.
            with contextlib.suppress(Exception):
                await app.state.persistence.shutdown()

    app = FastAPI(title="meeting-support", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.ready = asyncio.Event()
    app.state.transcriber = transcriber or _build_transcriber(settings)
    app.state.caption_engine = caption_engine or _build_caption_engine(settings)
    app.state.answer_engine = answer_engine or _build_answer_engine(settings)
    app.state.quick_answer_engine = quick_answer_engine or _build_quick_answer_engine(
        settings, answer_engine=app.state.answer_engine
    )
    app.state.persistence = persistence or _build_persistence(settings)
    app.include_router(health_router)
    app.include_router(stream_router)
    return app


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


def _build_answer_engine(settings: Settings):
    """Pick the answer engine, degrading rather than failing.

    Nothing to preload: there is no model and a startup probe of the provider would only add
    a failure mode, so readiness is unaffected by this.
    """
    try:
        return build_answer_engine(settings)
    except Exception:
        logger.exception("could not build the answer engine; answers are off")
        return None


def _build_quick_answer_engine(settings: Settings, *, answer_engine: object | None):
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
                "MS_ANSWER_QUICK_PROVIDER is set but there is no answer engine, so the "
                "pre-answer stage is off too."
            )
        return None
    try:
        return build_quick_answer_engine(settings)
    except Exception:
        logger.exception("could not build the pre-answer engine; answers stay single-stage")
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


async def _preload(app: FastAPI) -> None:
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
