"""The Whisper settings an admin can change from the dashboard, and the model swap they cause.

The environment (`MS_WHISPER_*`) gives the starting values. An admin can override any of them;
the overrides are stored in the same ``llm_config`` row as the answer settings, under their own
field names, so they survive a restart without a table of their own.

A change loads a new model **in the background**, while the current one keeps transcribing.
Only once the new one is ready is it swapped in -- through :class:`SwappableTranscriber`, which
every session holds, so running sessions move to the new model at their next utterance. The old
model is released after the utterances already running on it finish. A model that fails to load
(a typo'd name, a CUDA device on a CPU box) leaves the current one in place, and the error is
shown in the dashboard.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Callable, Mapping
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from config import Settings
from transcriber import TranscriptResult

logger = logging.getLogger(__name__)

#: The model sizes faster-whisper downloads by name. A path or a Hugging Face repo id also
#: works, so the field is free text; these are what the dashboard offers.
WHISPER_MODELS: tuple[str, ...] = (
    "tiny",
    "tiny.en",
    "base",
    "base.en",
    "small",
    "small.en",
    "medium",
    "medium.en",
    "large-v3",
    "large-v3-turbo",
    "distil-large-v3",
)

Device = Literal["cpu", "cuda", "auto"]
ComputeType = Literal[
    "int8",
    "int8_float32",
    "int8_float16",
    "int8_bfloat16",
    "float16",
    "bfloat16",
    "float32",
    "default",
]


class WhisperSettings(BaseModel):
    """The Whisper settings in force. Field names match `Settings`, and so `MS_WHISPER_*`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    whisper_model: str = Field(min_length=1, max_length=200)
    whisper_device: Device
    whisper_compute_type: ComputeType
    #: 0 lets CTranslate2 pick.
    whisper_cpu_threads: int = Field(ge=0, le=128)
    #: How many utterances may be transcribed at once. One client needs 2 (mic + speaker).
    whisper_num_workers: int = Field(ge=1, le=16)


WHISPER_FIELDS: tuple[str, ...] = tuple(WhisperSettings.model_fields)


class WhisperPatch(BaseModel):
    """The body of a write: any of the fields, nothing else."""

    model_config = ConfigDict(extra="forbid")

    whisper_model: str | None = Field(default=None, min_length=1, max_length=200)
    whisper_device: Device | None = None
    whisper_compute_type: ComputeType | None = None
    whisper_cpu_threads: int | None = Field(default=None, ge=0, le=128)
    whisper_num_workers: int | None = Field(default=None, ge=1, le=16)


_ADAPTERS: dict[str, TypeAdapter] = {
    name: TypeAdapter(WhisperPatch.model_fields[name].annotation) for name in WHISPER_FIELDS
}


def from_env(settings: Settings) -> WhisperSettings:
    """The values the environment gives, before any override."""
    values = {name: getattr(settings, name) for name in WHISPER_FIELDS}
    try:
        return WhisperSettings(**values)
    except ValidationError:
        # An environment value outside what the dashboard accepts (an unusual compute type,
        # say). It is still what the operator asked for, so it is used as given.
        return WhisperSettings.model_construct(**values)


def stored_overrides(raw: Mapping[str, Any]) -> dict[str, Any]:
    """The Whisper entries of a stored row, each one dropped on its own if it is unusable."""
    clean: dict[str, Any] = {}
    for name in WHISPER_FIELDS:
        if name not in raw or raw[name] is None:
            continue
        try:
            clean[name] = _ADAPTERS[name].validate_python(raw[name])
        except ValidationError:
            logger.warning("ignoring stored %s=%r: not a value this build accepts", name, raw[name])
    return clean


def effective(base: WhisperSettings, overrides: Mapping[str, Any]) -> WhisperSettings:
    return base.model_copy(update=dict(overrides))


#: Builds an unloaded transcriber from settings. Injected, so tests need no model.
TranscriberBuilder = Callable[[WhisperSettings], Any]


class SwappableTranscriber:
    """The transcriber every session holds: a stable handle around whichever model is current."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner

    async def transcribe(
        self, audio: np.ndarray, *, language: str | None = None, prompt: str | None = None
    ) -> TranscriptResult:
        return await self.inner.transcribe(audio, language=language, prompt=prompt)

    @property
    def description(self) -> str:
        return self.inner.description

    @property
    def loaded(self) -> bool:
        return bool(getattr(self.inner, "loaded", True))

    def load(self) -> None:
        self.inner.load()

    async def load_async(self) -> None:
        await self.inner.load_async()

    def shutdown(self) -> None:
        self.inner.shutdown()


class WhisperRuntime:
    """Which Whisper settings are in force, and the background load of a new model."""

    def __init__(
        self,
        *,
        base: WhisperSettings,
        transcriber: SwappableTranscriber,
        build: TranscriberBuilder | None,
    ) -> None:
        self.base = base
        self.transcriber = transcriber
        self._build = build
        self.overrides: dict[str, Any] = {}
        #: What the running model was built from.
        self.active: WhisperSettings = base
        #: What is loading now, if anything.
        self.pending: WhisperSettings | None = None
        #: Why the last load failed, until a later one succeeds.
        self.error: str | None = None
        self._task: asyncio.Task | None = None

    @property
    def settings(self) -> WhisperSettings:
        """What the stored row asks for -- which is `active` once any load has finished."""
        return effective(self.base, self.overrides)

    def prepare(self, overrides: Mapping[str, Any]) -> None:
        """At startup, before the first load: build the model the stored row asks for."""
        self.overrides = dict(overrides)
        wanted = self.settings
        if self._build is None or wanted == self.active:
            return
        try:
            self.transcriber.inner = self._build(wanted)
            self.active = wanted
        except Exception as exc:
            logger.exception("could not build the stored Whisper settings; using the environment's")
            self.error = str(exc)

    def apply(self, overrides: Mapping[str, Any]) -> None:
        """Record new overrides and, if the model they describe differs, start loading it."""
        self.overrides = dict(overrides)
        wanted = self.settings
        if self._build is None:
            # An injected transcriber (a test): nothing can be rebuilt, so just record it.
            self.active = wanted
            return
        if wanted == self.active and self.pending is None:
            return
        if self.pending == wanted:
            return
        if self._task is not None:
            self._task.cancel()
        if wanted == self.active:
            self.pending = None
            return
        self.pending = wanted
        self._task = asyncio.create_task(self._load(wanted), name="whisper-reload")

    async def _load(self, wanted: WhisperSettings) -> None:
        fresh = None
        try:
            fresh = self._build(wanted)
            await fresh.load_async()
        except asyncio.CancelledError:
            if fresh is not None:
                fresh.shutdown()
            raise
        except Exception as exc:
            logger.exception("could not load Whisper %s; keeping %s", wanted, self.active)
            if self.pending == wanted:
                self.pending = None
                self.error = f"{type(exc).__name__}: {exc}"
            return
        if self.pending != wanted:
            # Superseded while loading.
            await asyncio.to_thread(_release, fresh)
            return
        old = self.transcriber.inner
        self.transcriber.inner = fresh
        self.active = wanted
        self.pending = None
        self.error = None
        logger.info("Whisper is now %s", fresh.description)
        # Let the utterances already running on the old model finish, then free it.
        await asyncio.to_thread(_release, old)

    async def shutdown(self) -> None:
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
        self.transcriber.shutdown()


def _release(transcriber: Any) -> None:
    retire = getattr(transcriber, "retire", None)
    if retire is not None:
        retire()
    else:
        transcriber.shutdown()
