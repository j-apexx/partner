"""The admin API for the answer configuration.

Reading is for any account, writing for an admin -- except the prompts (the brief and the
output contracts, the settings that are prose), which only an admin is shown: a user's answers
are written under them, but their text is the server's own. A Pro or Max user writes their own
instead; see ``routes/prompt_sets.py``. Every write is: validate, commit to Postgres
in one statement, apply what came *back* from that statement, answer with the resulting state.
Database first, because the row is the source of truth and a restart has to reproduce whatever
the operator was just shown; the row that came back rather than the request, because two admins
writing different fields at the same moment must not lose each other's.

The non-secret settings are edited as a partial map (``PATCH``) and cleared by name
(``DELETE``). ``PUT``-replaces-everything is the tidier model and is deliberately not used: the
keys are redacted on read, so a GET-edit-PUT round trip would either store a redaction token as
somebody's API key or wipe the other keys. Keys therefore have their own routes and are
addressed by fingerprint, which is also what makes "delete whichever key keeps 401ing" possible
without the operator holding the rest of them.

Everything a change does to the running server happens through ``app.state.llm`` -- see
``runtime.py``. The next ask picks it up; an ask already in flight finishes under the
configuration it started with.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from auth import AccountDep, AdminDep, ControlDep, error
from config import ANSWER_PROVIDERS, Settings
from keypool import fingerprint
from llm_config import (
    FIELD_DESCRIPTORS,
    LLM_OVERRIDABLE,
    PROVIDER_KEY_FIELDS,
    LlmOverridePatch,
    redact,
    sources,
    validate_stored,
)
from runtime import LlmRuntime
from store.control import ControlStore, StoredLlmConfig
from whisper_config import WHISPER_FIELDS, WHISPER_MODELS, WhisperPatch, WhisperRuntime
from whisper_config import stored_overrides as whisper_overrides

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/config", tags=["config"])


class KeyBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: str = Field(min_length=8)


class KeysBody(BaseModel):
    model_config = ConfigDict(extra="forbid")

    keys: list[str]


@router.get("/llm")
async def get_llm_config(
    request: Request,
    control: ControlDep,
    account: AccountDep,
) -> dict:
    """The configuration in force, where each value came from, and the keys' health. The
    prompts are left out for anyone but an admin."""
    return await snapshot(request, control, endings=account.is_admin, prompts=account.is_admin)


@router.patch("/llm")
async def patch_llm_config(
    patch: LlmOverridePatch,
    request: Request,
    control: ControlDep,
    admin: AdminDep,
) -> dict:
    """Set one or more settings. Anything not named is left alone."""
    values = patch.model_dump(exclude_unset=True)
    if not values:
        raise error(422, "empty_patch", "send at least one setting to change")
    stored = await control.patch_llm_config(values, by=admin.id)
    await apply(request, stored, reason=f"PATCH by {admin.email}")
    return await snapshot(request, control, stored, endings=True)


@router.delete("/llm")
async def clear_llm_config(
    request: Request,
    control: ControlDep,
    admin: AdminDep,
) -> dict:
    """Drop every answer override, including the keys: back to the defaults.

    Names the answer fields rather than clearing the row, which also holds the Whisper settings.
    """
    stored = await control.clear_llm_overrides(list(LLM_OVERRIDABLE), by=admin.id)
    await apply(request, stored, reason=f"DELETE by {admin.email}")
    return await snapshot(request, control, stored, endings=True)


@router.delete("/llm/{field}")
async def clear_llm_override(
    field: str,
    request: Request,
    control: ControlDep,
    admin: AdminDep,
) -> dict:
    """Drop one override, restoring whatever the environment or the default said.

    A field with no override is a 200 and a no-op: DELETE is idempotent, and "it is already
    not overridden" is the state the caller asked for.
    """
    if field not in LLM_OVERRIDABLE:
        raise error(404, "unknown_field", f"{field} is not a setting this API manages")
    stored = await control.clear_llm_overrides([field], by=admin.id)
    await apply(request, stored, reason=f"DELETE {field} by {admin.email}")
    return await snapshot(request, control, stored, endings=True)


@router.post("/llm/keys/{provider}")
async def add_provider_key(
    provider: str,
    body: KeyBody,
    request: Request,
    control: ControlDep,
    admin: AdminDep,
) -> dict:
    """Add one key to a provider's rotation.

    Added to the list *in force*, not to the stored one, so adding a key to a provider whose
    keys came from the environment keeps those keys rotating -- the alternative silently drops
    them, which mid-interview is the worse surprise by far. The response's `sources` then shows
    this field as `db`, and a warning says the environment value is no longer consulted.
    """
    field = _key_field(provider)
    keys = list(_keys_in_force(request, field))
    key = body.key.strip()
    if fingerprint(key) in {fingerprint(existing) for existing in keys}:
        raise error(409, "duplicate_key", "that key is already in this provider's rotation")
    keys.append(key)
    stored = await control.set_provider_keys(field, keys, by=admin.id)
    await apply(request, stored, reason=f"add {provider} key by {admin.email}")
    return await snapshot(request, control, stored, endings=True)


@router.put("/llm/keys/{provider}")
async def set_provider_keys(
    provider: str,
    body: KeysBody,
    request: Request,
    control: ControlDep,
    admin: AdminDep,
) -> dict:
    """Replace a provider's whole key list, for setting several up at once.

    An empty list is allowed and means "this provider has no keys", which turns off any stage
    pointed at it -- the response says so in `warnings`.
    """
    keys = [key.strip() for key in body.keys if key.strip()]
    stored = await control.set_provider_keys(_key_field(provider), keys, by=admin.id)
    await apply(request, stored, reason=f"replace {provider} keys by {admin.email}")
    return await snapshot(request, control, stored, endings=True)


@router.delete("/llm/keys/{provider}/{key_fingerprint}")
async def delete_provider_key(
    provider: str,
    key_fingerprint: str,
    request: Request,
    control: ControlDep,
    admin: AdminDep,
) -> dict:
    """Remove one key, by the fingerprint the GET showed."""
    field = _key_field(provider)
    keys = [key for key in _keys_in_force(request, field) if fingerprint(key) != key_fingerprint]
    if len(keys) == len(_keys_in_force(request, field)):
        raise error(404, "unknown_key", f"no {provider} key with fingerprint {key_fingerprint}")
    stored = await control.set_provider_keys(field, keys, by=admin.id)
    await apply(request, stored, reason=f"remove {provider} key by {admin.email}")
    return await snapshot(request, control, stored, endings=True)


@router.delete("/llm/keys/{provider}/{key_fingerprint}/cooldown")
async def clear_key_cooldown(
    provider: str,
    key_fingerprint: str,
    request: Request,
    control: ControlDep,
    admin: AdminDep,
) -> dict:
    """Put a cooling key back into rotation now.

    For the operator who has just fixed the billing and does not want to wait out the fifteen
    minutes the pool guessed. Touches no row: a cooldown is live state, not configuration.
    """
    _key_field(provider)
    run: LlmRuntime = request.app.state.llm.current()
    pool = run.pools.get(provider)
    if pool is None or not pool.clear_cooldown(key_fingerprint):
        raise error(404, "unknown_key", f"no {provider} key with fingerprint {key_fingerprint}")
    logger.info("%s key %s put back in rotation by %s", provider, key_fingerprint, admin.email)
    return await snapshot(request, control, endings=True)


# ------------------------------------------------------------------ whisper


@router.get("/whisper")
async def get_whisper_config(request: Request, control: ControlDep, account: AccountDep) -> dict:
    """The Whisper settings in force, which of them are overridden, and any model loading."""
    return await whisper_snapshot(request, control)


@router.patch("/whisper")
async def patch_whisper_config(
    patch: WhisperPatch, request: Request, control: ControlDep, admin: AdminDep
) -> dict:
    """Change one or more Whisper settings. The new model loads in the background; the current
    one keeps transcribing until it is ready."""
    values = patch.model_dump(exclude_none=True)
    if not values:
        raise error(422, "empty_patch", "send at least one setting to change")
    stored = await control.patch_llm_config(values, by=admin.id)
    _apply_whisper(request, stored, reason=f"PATCH by {admin.email}")
    return await whisper_snapshot(request, control, stored)


@router.delete("/whisper")
async def clear_whisper_config(request: Request, control: ControlDep, admin: AdminDep) -> dict:
    """Drop every Whisper override: back to what the environment says."""
    stored = await control.clear_llm_overrides(list(WHISPER_FIELDS), by=admin.id)
    _apply_whisper(request, stored, reason=f"DELETE by {admin.email}")
    return await whisper_snapshot(request, control, stored)


@router.delete("/whisper/{field}")
async def clear_whisper_override(
    field: str, request: Request, control: ControlDep, admin: AdminDep
) -> dict:
    """Drop one Whisper override."""
    if field not in WHISPER_FIELDS:
        raise error(404, "unknown_field", f"{field} is not a Whisper setting")
    stored = await control.clear_llm_overrides([field], by=admin.id)
    _apply_whisper(request, stored, reason=f"DELETE {field} by {admin.email}")
    return await whisper_snapshot(request, control, stored)


def _apply_whisper(request: Request, stored: StoredLlmConfig, *, reason: str) -> None:
    overrides = whisper_overrides(stored.overrides)
    logger.info("Whisper config (%s): %s", reason, overrides or "environment defaults")
    request.app.state.whisper.apply(overrides)


async def whisper_snapshot(
    request: Request, control: ControlStore, stored: StoredLlmConfig | None = None
) -> dict:
    whisper: WhisperRuntime = request.app.state.whisper
    if stored is None and control.available:
        stored = await control.load_llm_config()
    overrides = dict(whisper.overrides)
    return {
        "effective": whisper.settings.model_dump(),
        "overrides": overrides,
        "defaults": whisper.base.model_dump(),
        "sources": {name: ("db" if name in overrides else "env") for name in WHISPER_FIELDS},
        "models": list(WHISPER_MODELS),
        "active": whisper.transcriber.description,
        "loading": (
            f"{whisper.pending.whisper_model} "
            f"({whisper.pending.whisper_device}/{whisper.pending.whisper_compute_type})"
            if whisper.pending is not None
            else None
        ),
        "error": whisper.error,
        "updated_at": stored.updated_at if stored else None,
        "updated_by": stored.updated_by if stored else None,
    }


# ------------------------------------------------------------------ bad requests


async def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Turn pydantic's 422 into this project's ``{code, message}``, and explain the common one.

    Registered app-wide (see ``create_app``) for two reasons. The shape: every other error the
    server produces, over HTTP or the WebSocket, is a code and a message, and one route family
    answering with ``{"detail": [{"loc": ...}]}`` would be the odd one out. And the content:
    the mistakes an operator actually makes are PATCHing a key field (which is write-only) or
    a setting the environment owns, and "Extra inputs are not permitted" says neither.
    """
    return JSONResponse(
        status_code=422,
        content={"detail": {"code": "invalid_body", "message": _explain(exc.errors())}},
    )


def _explain(errors: list[dict]) -> str:
    parts = []
    for item in errors:
        location = [str(part) for part in item.get("loc", ()) if part != "body"]
        field = location[-1] if location else "the request body"
        if item.get("type") == "extra_forbidden" and field in PROVIDER_KEY_FIELDS:
            provider = field.removesuffix("_api_keys")
            parts.append(
                f"{field} is write-only: add a key with POST /v1/config/llm/keys/{provider} "
                f"and remove one by its fingerprint, so a redacted list can never be sent back"
            )
        elif item.get("type") == "extra_forbidden" and field in WHISPER_FIELDS:
            parts.append(f"{field} is a Whisper setting: change it with PATCH /v1/config/whisper")
        elif item.get("type") == "extra_forbidden" and field in Settings.model_fields:
            parts.append(
                f"{field} is configured by the environment (MS_{field.upper()}) and cannot be "
                "changed here; this API covers the answer settings and the provider keys"
            )
        elif item.get("type") == "extra_forbidden":
            parts.append(f"{field} is not a setting this API manages")
        else:
            parts.append(f"{'.'.join(location) or 'body'}: {item.get('msg', 'is invalid')}")
    return "; ".join(parts)


# ------------------------------------------------------------------ helpers


def _key_field(provider: str) -> str:
    if provider not in ANSWER_PROVIDERS:
        raise error(404, "unknown_provider", f"{provider} is not a provider this server can drive")
    return f"{provider}_api_keys"


def _keys_in_force(request: Request, field: str) -> tuple[str, ...]:
    return tuple(getattr(request.app.state.llm.current().settings, field))


async def apply(request: Request, stored: StoredLlmConfig, *, reason: str) -> None:
    """Hand a stored row to the runtime, dropping anything this build cannot use."""
    overrides, dropped = validate_stored(stored.merged())
    if dropped:
        # Written by a different build, or edited by hand. Logged once; the response says so.
        logger.warning("ignoring stored LLM settings this build does not accept: %s", dropped)
    await request.app.state.llm.apply(overrides, reason=reason)


async def snapshot(
    request: Request,
    control: ControlStore,
    stored: StoredLlmConfig | None = None,
    *,
    endings: bool = False,
    prompts: bool = True,
) -> dict:
    """The one response shape every route here returns.

    One shape rather than several, so a caller does not have to learn what each verb gives
    back, and so a write always answers with the state it produced. ``endings`` adds each
    key's last few characters, and is for an admin only: any account may read this.
    ``prompts=False`` leaves out every prose setting -- value, override, source and default --
    for the same reason.
    """
    if stored is None:
        stored = await control.load_llm_config()
    run: LlmRuntime = request.app.state.llm.current()
    # What is actually in force, which is not quite the row: a value this build could not use
    # was dropped on the way in (see `apply`).
    overrides = dict(run.overrides)
    effective = {name: getattr(run.settings, name) for name in LLM_OVERRIDABLE}
    _, dropped = validate_stored(stored.merged()) if stored else ({}, [])
    fields = FIELD_DESCRIPTORS
    setting_sources = sources(overrides)
    if not prompts:
        effective = _without_prompts(effective)
        overrides = _without_prompts(overrides)
        setting_sources = _without_prompts(setting_sources)
        fields = _without_prompts(fields)
    return {
        "effective": redact(effective),
        "overrides": redact(overrides),
        "sources": setting_sources,
        # The type, accepted values and default of each setting, generated from `LlmSettings`.
        # Constant for the life of the process, and returned on every response rather than from
        # a route of its own: it is what makes the response renderable without a second request.
        # It carries the *defaults*, which since the output contracts moved in here means a few
        # kilobytes of prose -- still small against a payload that already holds every value
        # twice over, and it is what the Reset button and the "default:" line are rendered from.
        "fields": fields,
        "keys": _keys(run, overrides, endings=endings),
        "engines": {
            "answers": run.answer_engine.description if run.answer_engine else None,
            "answers_quick": (
                run.quick_answer_engine.description if run.quick_answer_engine else None
            ),
            "answers_screen": (
                run.screen_answer_engine.description if run.screen_answer_engine else None
            ),
            "answers_fallback": (
                run.fallback_answer_engine.description if run.fallback_answer_engine else None
            ),
        },
        "revision": run.revision,
        "updated_at": stored.updated_at if stored else None,
        "updated_by": stored.updated_by if stored else None,
        "warnings": _warnings(run, overrides, dropped),
    }


#: The settings that are prompts rather than values: the brief and the output contracts.
PROMPT_FIELDS = frozenset(name for name, field in FIELD_DESCRIPTORS.items() if field["multiline"])


def _without_prompts(values: dict) -> dict:
    return {name: value for name, value in values.items() if name not in PROMPT_FIELDS}


def _keys(run: LlmRuntime, overrides: dict, *, endings: bool) -> dict[str, list[dict]]:
    """Per provider, each key's fingerprint and health -- never the key itself.

    With ``endings``, also each key's last few characters (`keypool.key_ending`), so an admin
    can match a key against the provider's console. Null otherwise.

    This is the diagnostic the rotation needs: "answers keep failing" is usually one key, and
    without this the only evidence is a log line.
    """
    health = run.key_health()
    out: dict[str, list[dict]] = {}
    for provider in ANSWER_PROVIDERS:
        field = f"{provider}_api_keys"
        source = "db" if field in overrides else "env"
        out[provider] = [
            {
                "fingerprint": key.fingerprint,
                "ending": (key.ending or None) if endings else None,
                "state": key.state,
                "cooling_for_s": key.cooling_for_s,
                "failures": key.failures,
                "last_error": key.last_error,
                "source": source,
            }
            for key in health.get(provider, ())
        ]
    return out


def _warnings(run: LlmRuntime, overrides: dict, dropped: list[str]) -> list[str]:
    """What the operator needs told *now*, in the response that caused it.

    A configuration can turn answers off without being invalid -- a provider with no key is the
    obvious one -- and the engine's own log line is no use to somebody holding a 200 response.
    Finding out mid-interview instead is the failure this list exists to prevent.
    """
    out = []
    settings = run.settings
    if settings.answer_provider != "off" and run.answer_engine is None:
        out.append(
            f"answers are OFF: {settings.answer_provider} has no usable key. Add one with "
            f"POST /v1/config/llm/keys/{settings.answer_provider}."
        )
    if (
        settings.answer_quick_provider != "off"
        and run.answer_engine is not None
        and run.quick_answer_engine is None
    ):
        out.append(
            f"the pre-answer stage is OFF: {settings.answer_quick_provider} has no usable key."
        )
    if dropped:
        out.append(
            "these stored settings are not accepted by this build and are being ignored: "
            + ", ".join(sorted(dropped))
        )
    return out
