from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator

from fastapi import FastAPI

from config import Settings
from routes import health_router, stream_router
from transcriber import FasterWhisperTranscriber

logger = logging.getLogger(__name__)


def create_app(
    settings: Settings | None = None,
    *,
    transcriber: object | None = None,
    partial_transcriber: object | None = None,
) -> FastAPI:
    """Build the app.

    ``transcriber`` is injectable so the protocol and session layers can be tested without
    loading a model.
    """
    settings = settings or Settings()

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Load the model up front rather than on the first connection: a cold install
        # downloads several hundred MB, and we would otherwise hang the first client.
        preload = asyncio.create_task(_preload(app), name="preload-model")
        try:
            yield
        finally:
            preload.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await preload
            app.state.transcriber.shutdown()
            if app.state.partial_transcriber is not None:
                app.state.partial_transcriber.shutdown()

    app = FastAPI(title="meeting-support", version="0.1.0", lifespan=lifespan)
    app.state.settings = settings
    app.state.ready = asyncio.Event()
    app.state.transcriber = transcriber or FasterWhisperTranscriber(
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
    app.state.partial_transcriber = partial_transcriber or (
        FasterWhisperTranscriber(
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
        if settings.enable_partials
        else None
    )
    app.include_router(health_router)
    app.include_router(stream_router)
    return app


async def _preload(app: FastAPI) -> None:
    await app.state.transcriber.load_async()
    # Ready as soon as the transcription model is up. The caption model is an enhancement:
    # waiting for it would delay every client, and failing on it would take down a server
    # that is perfectly capable of producing transcripts.
    app.state.ready.set()
    logger.info("server ready")

    if app.state.partial_transcriber is not None:
        try:
            await app.state.partial_transcriber.load_async()
            logger.info("live captions ready")
        except Exception:
            logger.exception("caption model failed to load; falling back to finals only")
            app.state.partial_transcriber = None


def app_factory() -> FastAPI:
    """Entry point for ``uvicorn --factory --app-dir src app:app_factory``."""
    return create_app()
