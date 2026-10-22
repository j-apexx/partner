from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

router = APIRouter()


@router.get("/healthz")
async def healthz(request: Request) -> JSONResponse:
    """503 until the model is loaded, so callers can wait for a usable server."""
    state = request.app.state
    ready = state.ready.is_set()
    # One snapshot, so the two engine names and the key counts below cannot come from different
    # configurations if one is applied while this response is being built.
    run = state.llm.current()
    body = {
        "status": "ok" if ready else "loading",
        "model": state.transcriber.description,
        "captions": (
            state.caption_engine.description if state.caption_engine is not None else None
        ),
        "answers": (run.answer_engine.description if run.answer_engine is not None else None),
        "answers_quick": (
            run.quick_answer_engine.description if run.quick_answer_engine is not None else None
        ),
        "answers_screen": (
            run.screen_answer_engine.description if run.screen_answer_engine is not None else None
        ),
        "answers_fallback": (
            run.fallback_answer_engine.description
            if run.fallback_answer_engine is not None
            else None
        ),
        # Whether the answer settings in force came from the stored row or are just the code
        # defaults -- which, since the keys are part of them, is also "whether this server has
        # been configured to answer at all".
        "llm_config": "db" if run.overrides else "defaults",
        # How many keys per provider are in rotation and how many are sitting out a cooldown,
        # so "answers keep failing" can be told from "answers are off" without reading logs.
        #
        # Counts only, deliberately: a key fingerprint is not secret but it is an inventory of
        # somebody's provider accounts, and this endpoint is unauthenticated. `null` means no
        # keys are configured at all, the same convention as `answers` above.
        "answer_keys": run.key_counts() or None,
        # Whether `POST /v1/auth/signup` works. Here because the desktop client needs it before
        # it has an account to authenticate with -- so it cannot be behind a token -- and a
        # sign-up tab that 403s on submit is worse than one that is not offered. A boolean
        # rather than the null-means-unconfigured convention above: this one is a setting with
        # two states, not a capability that may be missing.
        "signup": state.settings.signup_enabled,
        # Whether a new account waits for an admin before it can log in, so the client can say
        # so on the sign-up form rather than after it.
        "signup_approval": state.settings.signup_requires_approval,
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
