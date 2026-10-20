"""The stored half of the configuration: what the database may say, and how it becomes usable.

:class:`~config.LlmSettings` is the answer configuration, and the database is its only source
(see that class for why). This module owns the three things that sit between a row and a
running server: which fields the API may write, how a stored map becomes a validated
``LlmSettings``, and how any of it is allowed to be shown to a human.

Two rules hold the design together:

**The row is an override map, not a configuration.** Field name to value, and a field that is
absent takes the code default. So an operator who changes one setting has changed one setting,
and deleting that entry restores exactly the default. ``None`` is never the absence sentinel --
it is a legitimate *value* for ``answer_max_tokens`` ("no cap") -- so absence is absence of a
key, which over JSON is what ``model_dump(exclude_unset=True)`` preserves.

**Validation happens at both edges, and they are not the same check.** The HTTP body goes
through ``LlmOverridePatch``, which is strict, because a human is waiting for a 422 that tells
them what they typed wrong. The stored row goes through ``validate_stored``, which is lenient
field by field, because a row written by a newer build must cost that entry rather than stop
this server from starting. Only then is an ``LlmSettings`` constructed -- by its own
constructor, so nothing reaches the answer path unvalidated.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import ConfigDict, TypeAdapter, ValidationError, create_model, field_validator

from config import ANSWER_PROVIDERS, LlmSettings, blank_means_unset, split_keys
from keypool import fingerprint
from whisper_config import WHISPER_FIELDS

logger = logging.getLogger(__name__)

#: Everything that may appear in a stored override map -- which is every field of
#: `LlmSettings`, by definition: that class *is* the set of settings the database owns, so
#: membership needs no second list here and cannot drift from it.
LLM_OVERRIDABLE: tuple[str, ...] = tuple(LlmSettings.model_fields)

#: One field per provider in the table, so adding a provider needs no edit here.
PROVIDER_KEY_FIELDS: tuple[str, ...] = tuple(f"{name}_api_keys" for name in ANSWER_PROVIDERS)

#: Fields the admin API may set directly, as a JSON object. The key lists are deliberately not
#: among them: they are write-only, addressed by fingerprint through their own routes, because
#: a redacted list cannot survive a read-edit-write cycle.
EDITABLE_FIELDS: tuple[str, ...] = tuple(
    name for name in LLM_OVERRIDABLE if name not in PROVIDER_KEY_FIELDS
)

#: Where a resolved value came from. There is no `env` any more: these settings have exactly
#: two possible origins, the stored row and the default in `LlmSettings`.
Source = Literal["db", "default"]

#: The fields where a blank string has to mean "no cap" rather than a validation error,
#: through the API exactly as through a `.env` file.
_NO_CAP_FIELDS = (
    "answer_max_tokens",
    "answer_quick_max_tokens",
    "screen_max_tokens",
    "screen_answer_max_tokens",
)


def _blank_is_no_cap(cls: type, value: object) -> object:
    return blank_means_unset(value)


#: The request body of a config write: every editable field, optional, nothing else allowed.
#:
#: Generated from `LlmSettings.model_fields` rather than hand-written, which buys three things
#: at once -- the `Literal` on `answer_provider` rejects a bad provider, a typo'd or
#: environment-only field is a 422 naming it, and the field set cannot drift. The annotations
#: are reused *unchanged*, so `None` is accepted exactly where `LlmSettings` accepts it (the
#: token caps) and rejected everywhere else; `model_dump(exclude_unset=True)` is then what
#: tells an absent field from an explicit null.
LlmOverridePatch = create_model(
    "LlmOverridePatch",
    __config__=ConfigDict(extra="forbid"),
    __validators__={
        "_blank_is_no_cap": field_validator(*_NO_CAP_FIELDS, mode="before")(
            classmethod(_blank_is_no_cap)
        )
    },
    **{name: (LlmSettings.model_fields[name].annotation, None) for name in EDITABLE_FIELDS},
)

#: One validator per overridable field, for the lenient read path.
_ADAPTERS: dict[str, TypeAdapter] = {
    name: TypeAdapter(LlmSettings.model_fields[name].annotation) for name in LLM_OVERRIDABLE
}

#: The settings `OpenAICompatibleAnswerEngine` freezes into itself at construction, per stage.
#: A change to any of these needs a new engine; a change to anything else -- the total timeout,
#: the delta flush window, the context sizes, the two output contracts,
#: `answer_quick_can_finish` -- is read from `Settings` on the ask path and takes effect with no
#: rebuild at all.
#:
#: The key lists are in both sets unconditionally: they are cheap to compare and a rotated key
#: must never be left live in an engine whose provider happens not to have changed.
ENGINE_FIELDS_PRIMARY: frozenset[str] = frozenset(
    {
        "answer_provider",
        "answer_model",
        "answer_base_url",
        "answer_temperature",
        "answer_max_tokens",
        "answer_reasoning_effort",
        "answer_connect_timeout_s",
        "answer_stall_timeout_s",
        "answer_retries",
        "answer_key_attempts",
        *PROVIDER_KEY_FIELDS,
    }
)
ENGINE_FIELDS_QUICK: frozenset[str] = frozenset(
    {
        "answer_quick_provider",
        "answer_quick_model",
        "answer_quick_base_url",
        "answer_quick_temperature",
        "answer_quick_max_tokens",
        "answer_quick_reasoning_effort",
        "answer_quick_connect_timeout_s",
        "answer_quick_stall_timeout_s",
        "answer_quick_retries",
        "answer_quick_key_attempts",
        *PROVIDER_KEY_FIELDS,
    }
)
#: The fallback answer engine's. It borrows the answer proper's temperature, cap, timeouts and
#: key attempts, and is skipped when it matches the answer proper's provider and model -- so
#: any change to the primary's own fields can change it too.
ENGINE_FIELDS_FALLBACK: frozenset[str] = frozenset(
    {
        "answer_fallback_provider",
        "answer_fallback_model",
        "answer_fallback_base_url",
        "answer_fallback_reasoning_effort",
        *ENGINE_FIELDS_PRIMARY,
    }
)
#: The screen-answer engine's. It borrows the answer proper's temperature, timeouts and key
#: attempts, so those count too.
ENGINE_FIELDS_SCREEN_ANSWER: frozenset[str] = frozenset(
    {
        "screen_answer_provider",
        "screen_answer_model",
        "screen_answer_base_url",
        "screen_answer_max_tokens",
        "screen_answer_reasoning_effort",
        *ENGINE_FIELDS_PRIMARY,
    }
)
#: The screen-analysis engine's. Its prompt, wait, timeout and context size are read per ask.
ENGINE_FIELDS_SCREEN: frozenset[str] = frozenset(
    {
        "screen_provider",
        "screen_model",
        "screen_base_url",
        "screen_max_tokens",
        "screen_reasoning_effort",
        "screen_timeout_s",
        "screen_key_attempts",
        *PROVIDER_KEY_FIELDS,
    }
)


def validate_stored(raw: Mapping[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """``(usable overrides, names that were dropped)`` for a row read from the database.

    Field by field on purpose. One unusable entry -- a setting this build has never heard of, a
    provider name from a newer release, a value edited by hand into something impossible --
    must cost that one entry and nothing else. The alternative is a server that will not start
    because of a row it could simply have ignored, which on this path means a live interview
    with no answers at all.
    """
    clean: dict[str, Any] = {}
    dropped: list[str] = []
    for name, value in raw.items():
        if name in WHISPER_FIELDS:
            # Stored in the same row, but owned by `whisper_config`.
            continue
        adapter = _ADAPTERS.get(name)
        if adapter is None:
            dropped.append(name)
            continue
        if name in PROVIDER_KEY_FIELDS:
            value = split_keys(value)
        elif name in _NO_CAP_FIELDS:
            value = blank_means_unset(value)
        try:
            clean[name] = adapter.validate_python(value)
        except ValidationError:
            dropped.append(name)
    return clean, dropped


def effective(overrides: Mapping[str, Any]) -> LlmSettings:
    """The configuration to answer with: the stored overrides over the code defaults.

    Through ``LlmSettings``' own constructor, so every value that reaches the answer path has
    been validated by the model that declares it -- the callers' own validation (strict for a
    request, lenient for a row) decides *what* to pass, not whether it is well-formed.
    """
    return LlmSettings(**dict(overrides))


def sources(overrides: Mapping[str, Any]) -> dict[str, Source]:
    """Whether each field's value is the stored one or the default.

    Two origins, so this is nearly trivial -- and still worth returning, because "is this
    value mine or the default?" is the first question anyone reading a configuration asks.
    """
    return {name: ("db" if name in overrides else "default") for name in LLM_OVERRIDABLE}


def _descriptor(name: str, schema: Mapping[str, Any]) -> dict[str, Any]:
    """One setting, described well enough for a form field to be built from it.

    ``Optional[int]`` reaches JSON Schema as ``anyOf: [{integer}, {null}]``, so nullability is
    unpacked here into a flag rather than left as a shape every consumer has to re-handle --
    and "may be null" is the interesting half for the two token caps, where null *is* a value
    ("no cap") rather than an absence.
    """
    options = list(schema.get("anyOf") or [schema])
    concrete = [option for option in options if option.get("type") != "null"]
    first = concrete[0] if concrete else {}
    return {
        "type": first.get("type", "string"),
        # Present only for the `Literal` fields -- the providers and the reasoning efforts --
        # where it is the complete set of accepted values, so the form offers a select.
        "enum": first.get("enum"),
        "nullable": len(concrete) < len(options),
        # Declared on the field (`json_schema_extra`), not guessed from the value: the two
        # output contracts are pages of prose and a one-line text input cannot edit them, but
        # "the current value happens to contain a newline" is not the same statement -- a
        # contract blanked to "" still needs the textarea to be typed back into.
        "multiline": bool(schema.get("multiline")),
        "default": schema.get("default"),
        # The provider key lists are write-only and addressed by fingerprint through their own
        # routes; a form must not offer them as text inputs. See EDITABLE_FIELDS.
        "editable": name in EDITABLE_FIELDS,
    }


#: Every overridable setting's type, accepted values, nullability and default.
#:
#: Generated from the model rather than written down, for the same reason as
#: ``LlmOverridePatch``: a dashboard that hard-coded the type of each knob would be wrong the
#: first time one changed, and silently -- a number rendered as a text box still submits, and
#: the 422 lands on whoever was mid-interview.
FIELD_DESCRIPTORS: dict[str, dict[str, Any]] = {
    name: _descriptor(name, schema)
    for name, schema in LlmSettings.model_json_schema()["properties"].items()
}


def redact(values: Mapping[str, Any]) -> dict[str, Any]:
    """``values`` with every provider key replaced by its fingerprint.

    Everything that leaves this server goes through here. Fingerprints rather than a `"***"`
    placeholder: a placeholder is a value an operator can send back, and the moment one does,
    the stored key is the string `"***"`.
    """
    out = dict(values)
    for name in PROVIDER_KEY_FIELDS:
        if name in out:
            keys = out[name] or []
            out[name] = [fingerprint(key) for key in keys if isinstance(key, str)]
    return out


#: How much of a long string value the log line shows. The output contracts are a couple of
#: kilobytes of prose each, and a log nobody can read is a log nobody reads: what matters there
#: is *that* one is overridden, which the first few words say as well as all of them.
_DESCRIBE_MAX_CHARS = 60


def describe(overrides: Mapping[str, Any]) -> str:
    """The override map as one log line, with the keys counted rather than shown.

    Logged at startup and on every change, because the precedence here is only surprising
    while it is invisible.
    """
    if not overrides:
        return "none"
    parts = []
    for name, value in sorted(overrides.items()):
        if name in PROVIDER_KEY_FIELDS:
            parts.append(f"{name}=<{len(value or [])} key(s)>")
        elif isinstance(value, str) and len(value) > _DESCRIBE_MAX_CHARS:
            head = value[:_DESCRIBE_MAX_CHARS]
            parts.append(f"{name}={head!r}... ({len(value)} chars)")
        else:
            parts.append(f"{name}={value!r}")
    return ", ".join(parts)
