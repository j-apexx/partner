from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

router = APIRouter()


@router.get("/healthz")
async def healthz(request: Request) -> JSONResponse:
    """503 until the model is loaded, so callers can wait for a usable server."""
    state = request.app.state
    ready = state.ready.is_set()
    body = {
        "status": "ok" if ready else "loading",
        "model": state.transcriber.description,
        "captions": (
            state.caption_engine.description if state.caption_engine is not None else None
        ),
        "answers": (state.answer_engine.description if state.answer_engine is not None else None),
        "answers_quick": (
            state.quick_answer_engine.description if state.quick_answer_engine is not None else None
        ),
        # Cached by the persistence layer, never measured here: /healthz is polled, and a
        # blackholed Redis must not hang it. `null` means "not configured on this server",
        # the same convention as `captions` and `answers` above.
        #
        # Readiness deliberately does not depend on either. A degraded store does not make a
        # server that is perfectly capable of transcribing look down -- the same call as
        # `/healthz` going green before the caption model has loaded.
        **state.persistence.status(),
    }
    return JSONResponse(body, status_code=200 if ready else 503)
