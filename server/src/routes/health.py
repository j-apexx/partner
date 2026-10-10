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
        "partials": state.settings.enable_partials,
    }
    return JSONResponse(body, status_code=200 if ready else 503)
