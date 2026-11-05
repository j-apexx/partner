"""The Interview Coach's own model calls: analysing, grading, judging and rewriting.

These go to the provider named by ``coach_provider`` (Gemini unless an admin says otherwise),
on the same keys the answers use, through the same pool -- so a key the coach rate-limits is
one the next live ask knows to skip, and the coach needs no key, provider or SDK of its own.
The engine is :class:`answers.OpenAICompatibleAnswerEngine`, subclassed only to send a system
and user message of the coach's choosing and to ask for JSON: key rotation, failover, retries
and the provider's error messages all come with it.

Every call that the coach reads a decision from asks for a JSON object matching a pydantic
model. The schema goes to the provider as ``response_format`` (where the provider takes one --
if it refuses, the request is retried with plain JSON mode, then with none, the schema still
being in the prompt) and the reply is validated on the way back; a reply that does not validate
is asked for again once, with the validation error, before the call fails.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import json
import logging
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from answers import AnswerError, OpenAICompatibleAnswerEngine
from coach.pacer import Pacer
from keypool import KeyPool
from runtime import LlmRuntime

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

#: The longest a rate-limited call waits before trying again, whatever the provider says.
RATE_LIMIT_MAX_WAIT_S = 90.0

#: Failures a wait can fix, as long as the pool still has a key that is not spent: with several
#: keys, the last one tried may be out for the day while another is only out for the minute.
_WAITABLE = frozenset({"answer_rate_limited", "answer_quota"})

#: Failures of the request rather than the key -- a dropped connection, a stall, a 5xx -- which
#: a short wait and another try usually fix.
_TRANSIENT = frozenset(
    {"answer_upstream", "answer_stalled", "answer_timeout", "answer_unavailable"}
)

#: Failures no wait will fix: the request or the configuration is wrong.
PERMANENT = frozenset({"answer_auth", "answer_bad_request", "answer_region", "answer_too_large"})

#: Called with each piece of a reply as it streams, for the live view.
OnText = Callable[[str], Awaitable[None] | None]


class CoachModelError(RuntimeError):
    """A coach call that could not be completed. ``code`` is stable, the message is not.

    ``retryable`` says whether trying again in a minute or two can help: false for a
    misconfiguration, and for a quota that is out for the day on every key.
    """

    def __init__(self, code: str, message: str, *, retryable: bool | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = code not in PERMANENT if retryable is None else retryable


@dataclass(slots=True)
class Usage:
    """What the coach has spent on its own model, in characters: the providers this runs on
    do not all report tokens on a stream, and characters are honest about what was sent."""

    calls: int = 0
    sent_chars: int = 0
    received_chars: int = 0
    failures: int = 0
    #: Calls per model, so a run that fell back says how much of it did.
    by_model: dict[str, int] = field(default_factory=dict)

    def to_json(self) -> dict:
        return {
            "calls": self.calls,
            "sent_chars": self.sent_chars,
            "received_chars": self.received_chars,
            "failures": self.failures,
            "by_model": dict(self.by_model),
        }

    @classmethod
    def from_json(cls, data: dict | None) -> Usage:
        data = data or {}
        by_model = data.get("by_model")
        return cls(
            calls=int(data.get("calls", 0)),
            sent_chars=int(data.get("sent_chars", 0)),
            received_chars=int(data.get("received_chars", 0)),
            failures=int(data.get("failures", 0)),
            by_model={str(k): int(v) for k, v in by_model.items()}
            if isinstance(by_model, dict)
            else {},
        )


class CoachModel(Protocol):
    """What the runner needs from a model. The real one is :class:`CoachLlm`; tests script one."""

    description: str
    usage: Usage

    async def json(
        self,
        schema: type[T],
        *,
        system: str,
        user: str,
        label: str,
        on_text: OnText | None = None,
    ) -> T: ...

    async def aclose(self) -> None: ...


class _Engine(OpenAICompatibleAnswerEngine):
    def complete(
        self, *, system: str, user: str, response_format: dict | None, outcome: dict
    ) -> AsyncIterator[str]:
        body = self._body(system, user)
        if response_format is not None:
            body["response_format"] = response_format
        return self._stream_body(body, outcome)


class FallbackShare:
    """The key pool as the coach's fallback model sees it: no key past the coach's share.

    The fallback is usually the model live answers run on, and its daily quota is per key and
    shared with them. So the coach takes a key only while that key's requests today -- live
    ones included, as the pool counts them -- are under ``share`` of the daily limit.

    The limit is the configured one, else what the provider said the last time a key hit it.
    Until either is known there is no share to keep to, so the coach spends one key at a time,
    the most used first: the provider's first "used up" then names the limit at the cost of
    one key's day, rather than every key reaching the end of its day together.
    """

    def __init__(
        self, pool: KeyPool, model: str, *, share: float, daily_limit: int | None = None
    ) -> None:
        self.pool = pool
        self.model = model
        self.share = share
        self.configured_limit = daily_limit or None

    @property
    def provider(self) -> str:
        return self.pool.provider

    def __len__(self) -> int:
        return len(self.pool)

    def limit(self) -> int | None:
        return self.configured_limit or self.pool.daily_limit(self.model)

    def cap(self) -> int | None:
        """Requests per key per day the coach may bring a key to, or ``None`` when unknown.

        At least one whenever there is a share at all: half of a small limit rounding down to
        nothing would leave the coach with no requests while every key had some to spare."""
        limit = self.limit()
        if limit is None:
            return None
        return max(1, int(limit * self.share)) if self.share > 0 else 0

    def allowed(self, key_fingerprint: str) -> bool:
        cap = self.cap()
        return cap is None or self.pool.used_today(key_fingerprint, self.model) < cap

    def any_allowed(self) -> bool:
        return any(self.allowed(fp) for fp in self.pool.fingerprints)

    def acquire(self, exclude: frozenset[str] = frozenset(), *, model=None, order=None):
        over = frozenset(fp for fp in self.pool.fingerprints if not self.allowed(fp))
        if self.cap() is None:
            order = tuple(
                sorted(self.pool.fingerprints, key=lambda fp: -self.pool.used_today(fp, self.model))
            )
        return self.pool.acquire(exclude | over, model=self.model, order=order)

    def report_ok(self, lease) -> None:
        self.pool.report_ok(lease)

    def report_failure(self, lease, code, **kwargs) -> bool:
        return self.pool.report_failure(lease, code, **kwargs)


@dataclass(slots=True)
class CoachLlm:
    """The coach's model, over one provider's engine, with an optional fallback model.

    The fallback is for one situation: the coach's own model has used up today's quota on
    every key. A per-minute limit is waited out on the coach's model instead -- a minute's
    patience is cheaper than a weaker grader -- and the coach goes back to its own model as
    soon as a key has quota for it again.
    """

    engine: _Engine
    timeout_s: float
    usage: Usage = field(default_factory=Usage)
    #: The provider's keys, to ask how long until one is free and whether all are spent.
    pool: KeyPool | None = None
    fallback: _Engine | None = None
    fallback_keys: FallbackShare | None = None
    #: Seconds to wait before each retry of a rate-limited call, when neither the pool nor the
    #: provider knows better (they usually do, and that is used instead, up to
    #: ``RATE_LIMIT_MAX_WAIT_S``). A run is a background job: waiting out a free-tier minute
    #: beats failing a phase over it, and a burst of judgments can need a few minutes.
    rate_limit_waits: tuple[float, ...] = (20.0, 30.0, 45.0, 60.0, 60.0, 60.0)
    #: Things the run's log should say -- a switch to the fallback and back -- for the runner
    #: to take. Logged there rather than here because the run's log is the user's.
    notices: list[str] = field(default_factory=list)
    #: Downgraded once per model when the provider refuses structured output, so the next call
    #: does not pay for the same 400.
    _format_modes: dict[str, str] = field(default_factory=dict)
    _on_fallback: bool = False
    #: A coach run's: each request waits its turn (see `coach/pacer.py`). None, as for a
    #: session's overview, sends as soon as asked.
    pacer: Pacer | None = None

    @property
    def description(self) -> str:
        return self.engine.description

    async def aclose(self) -> None:
        await self.engine.shutdown()
        if self.fallback is not None:
            await self.fallback.shutdown()

    async def json(
        self,
        schema: type[T],
        *,
        system: str,
        user: str,
        label: str,
        on_text: OnText | None = None,
    ) -> T:
        system = f"{system}\n\n{schema_instructions(schema)}"
        problem: str | None = None
        for attempt in range(2):
            prompt = user if problem is None else f"{user}\n\n{_retry_note(problem)}"
            text = await self._text(schema, system=system, user=prompt, on_text=on_text)
            try:
                return schema.model_validate(extract_json(text))
            except (ValueError, ValidationError) as exc:
                problem = str(exc)[:1500]
                logger.info("coach %s: reply did not validate (attempt %d)", label, attempt + 1)
        self.usage.failures += 1
        raise CoachModelError("bad_reply", f"the coach model's reply to {label} was not usable")

    async def _text(
        self, schema: type[BaseModel], *, system: str, user: str, on_text: OnText | None
    ) -> str:
        waits = list(self.rate_limit_waits)
        while True:
            engine = self._choose()
            model = engine.model
            response_format = _response_format(schema, self._format_modes.get(model, "json_schema"))
            parts: list[str] = []
            self.usage.calls += 1
            self.usage.by_model[model] = self.usage.by_model.get(model, 0) + 1
            self.usage.sent_chars += len(system) + len(user)
            try:
                # The timeout inside the turn: waiting for one is not the provider being slow.
                async with (
                    self.pacer.turn() if self.pacer is not None else contextlib.nullcontext(),
                    asyncio.timeout(self.timeout_s),
                ):
                    async for piece in engine.complete(
                        system=system, user=user, response_format=response_format, outcome={}
                    ):
                        parts.append(piece)
                        self.usage.received_chars += len(piece)
                        if on_text is not None:
                            maybe = on_text(piece)
                            if maybe is not None:
                                await maybe
            except AnswerError as exc:
                if exc.code == "answer_bad_request" and self._downgrade(engine, exc):
                    continue
                if exc.code in _WAITABLE:
                    if engine is self.engine and self._fallback_open():
                        # The coach's model is out for the day; `_choose` now picks the other.
                        continue
                    if waits and not self._spent(engine):
                        wait = self._wait(engine, exc, waits.pop(0))
                        logger.info(
                            "%s limited the coach (%s); waiting %.0fs",
                            engine.description,
                            exc.code,
                            wait,
                        )
                        await asyncio.sleep(wait)
                        continue
                    if engine is self.fallback and self.pool is not None:
                        self.usage.failures += 1
                        raise CoachModelError(exc.code, self._both_out(), retryable=False) from exc
                    self.usage.failures += 1
                    raise CoachModelError(
                        exc.code, str(exc), retryable=not self._spent(engine)
                    ) from exc
                if engine is self.fallback and not self._fallback_open():
                    # The share ran out between choosing the fallback and asking it (another
                    # call took the last of it), which the engine reports as "no key".
                    self.usage.failures += 1
                    raise CoachModelError(
                        "answer_quota", self._both_out(), retryable=False
                    ) from exc
                if exc.code in _TRANSIENT and waits:
                    wait = self._wait(engine, exc, waits.pop(0))
                    logger.info(
                        "%s failed the coach (%s); retrying in %.0fs", engine.description, exc, wait
                    )
                    await asyncio.sleep(wait)
                    continue
                self.usage.failures += 1
                raise CoachModelError(exc.code, str(exc)) from exc
            except TimeoutError as exc:
                if waits:
                    wait = waits.pop(0)
                    logger.info(
                        "%s timed out on the coach; retrying in %.0fs", engine.description, wait
                    )
                    await asyncio.sleep(wait)
                    continue
                self.usage.failures += 1
                raise CoachModelError(
                    "timeout", f"the coach model took longer than {self.timeout_s:.0f}s"
                ) from exc
            if engine is self.engine and self._on_fallback:
                # Said once the coach's model has answered, not when its cooldown lapses.
                self._on_fallback = False
                self.notices.append(f"{model} has quota again; the coach is back on it.")
            return "".join(parts)

    # ------------------------------------------------------------------ which model

    def _fallback_open(self) -> bool:
        """Whether the coach's model is out for the day and the fallback has room."""
        if self.fallback is None or self.fallback_keys is None or self.pool is None:
            return False
        if not self.pool.spent(self.engine.model):
            return False
        return self.fallback_keys.any_allowed() and not self.pool.spent(self.fallback.model)

    def _choose(self) -> _Engine:
        if self.fallback is None or self.pool is None or not self.pool.spent(self.engine.model):
            return self.engine
        if not self._fallback_open():
            raise CoachModelError("answer_quota", self._both_out(), retryable=False)
        if not self._on_fallback:
            self._on_fallback = True
            self.notices.append(self._switch_notice())
        return self.fallback

    def _switch_notice(self) -> str:
        assert self.fallback is not None and self.fallback_keys is not None
        cap, limit = self.fallback_keys.cap(), self.fallback_keys.limit()
        keeps = (
            f"keeping to {cap} of each key's {limit} requests a day on it, so live interviews "
            "have the rest"
            if cap is not None
            else "one key at a time until Google says the daily limit, so live interviews keep "
            "the other keys"
        )
        return (
            f"{self.engine.model} has used up today's quota on every key. Continuing with "
            f"{self.fallback.model}, {keeps}."
        )

    def _both_out(self) -> str:
        primary = self.engine.model
        assert self.fallback is not None and self.fallback_keys is not None
        fallback = self.fallback.model
        if self.pool is not None and self.pool.spent(fallback):
            why = f"and so has {fallback}"
        else:
            cap, limit = self.fallback_keys.cap(), self.fallback_keys.limit()
            why = (
                f"and the coach has used its share of {fallback} ({cap} of each key's {limit} "
                "requests a day); the rest is kept for live interviews"
            )
        return (
            f"{primary} has used up today's quota on every key, {why}. Resume the run after "
            "the quota resets (midnight Pacific); finished work is kept."
        )

    # ------------------------------------------------------------------ waiting

    def _spent(self, engine: _Engine) -> bool:
        """Whether no wait short of tomorrow will help ``engine``."""
        if self.pool is None:
            return False
        if engine is self.fallback and self.fallback_keys is not None:
            if not self.fallback_keys.any_allowed():
                return True
        return self.pool.spent(engine.model)

    def _wait(self, engine: _Engine, exc: AnswerError, fallback: float) -> float:
        """How long until a key is worth asking again: the soonest cooldown in the pool, which
        holds each key's own retry delay, else what the provider said, else ``fallback``."""
        ready = self.pool.ready_in(engine.model) if self.pool is not None else 0.0
        wait = ready or exc.retry_after or fallback
        return min(max(wait, 1.0), RATE_LIMIT_MAX_WAIT_S)

    def _downgrade(self, engine: _Engine, exc: AnswerError) -> bool:
        """Step down from a schema to JSON mode to nothing, once each, on a 400 about it."""
        message = str(exc).lower()
        if not any(word in message for word in ("response_format", "schema", "json")):
            return False
        mode = self._format_modes.get(engine.model, "json_schema")
        if mode == "json_schema":
            mode = "json_object"
        elif mode == "json_object":
            mode = "none"
        else:
            return False
        self._format_modes[engine.model] = mode
        logger.warning("%s refused structured output; using %s", engine.description, mode)
        return True


def build_coach_model(run: LlmRuntime) -> CoachModel | None:
    """The coach's model under the configuration in force, or ``None`` when it has no key."""
    settings = run.settings
    base_url, keys, model = settings.coach_provider_config()
    pool = run.pools.get(settings.coach_provider)
    if not keys or pool is None or not model:
        return None

    def engine(name: str, keys: KeyPool | FallbackShare) -> _Engine:
        return _Engine(
            keys=keys,
            base_url=base_url,
            model=name,
            provider=settings.coach_provider,
            temperature=0.2,
            connect_timeout_s=10.0,
            # A thinking model can say nothing for a long time before its first token.
            stall_timeout_s=settings.coach_timeout_s,
            retries=1,
            # Every key before giving up: a run is a background job, and the key that answers
            # may well be the fifth. The live answers keep their smaller budget.
            key_attempts=len(pool),
            reasoning_effort=settings.coach_reasoning_effort,
            model_setting="coach_model",
        )

    fallback_model = settings.coach_fallback_model_name()
    fallback = fallback_keys = None
    if fallback_model and fallback_model != model and settings.coach_fallback_share > 0:
        fallback_keys = FallbackShare(
            pool,
            fallback_model,
            share=settings.coach_fallback_share,
            daily_limit=settings.coach_fallback_daily_limit,
        )
        fallback = engine(fallback_model, fallback_keys)
    return CoachLlm(
        engine=engine(model, pool),
        timeout_s=settings.coach_timeout_s,
        pool=pool,
        fallback=fallback,
        fallback_keys=fallback_keys,
    )


# ------------------------------------------------------------------ JSON


def schema_instructions(schema: type[BaseModel]) -> str:
    return (
        "Reply with a single JSON object and nothing else -- no prose before or after it, no "
        "code fence. It must match this JSON schema:\n"
        + json.dumps(inline_schema(schema), indent=1)
    )


def _retry_note(problem: str) -> str:
    return (
        "Your previous reply could not be used: "
        f"{problem}\nReply again with only the JSON object, matching the schema exactly."
    )


def _response_format(schema: type[BaseModel], mode: str) -> dict | None:
    if mode == "json_schema":
        return {
            "type": "json_schema",
            "json_schema": {"name": schema.__name__, "schema": inline_schema(schema)},
        }
    if mode == "json_object":
        return {"type": "json_object"}
    return None


def inline_schema(schema: type[BaseModel]) -> dict:
    """The model's JSON schema with every ``$ref`` expanded and titles dropped.

    Providers' structured-output modes accept a subset of JSON schema, and references are the
    part most often missing from it.
    """
    raw = schema.model_json_schema()
    defs = raw.pop("$defs", {})

    def expand(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                name = node["$ref"].rsplit("/", 1)[-1]
                return expand(copy.deepcopy(defs[name]))
            return {k: expand(v) for k, v in node.items() if k not in ("title", "default")}
        if isinstance(node, list):
            return [expand(v) for v in node]
        return node

    return expand(raw)


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def extract_json(text: str) -> Any:
    """The JSON object in a reply, tolerating a code fence or a sentence around it."""
    text = _FENCE.sub("", text.strip()).strip()
    try:
        return json.loads(text)
    except ValueError:
        pass
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("the reply contained no JSON object")
    return json.loads(text[start : end + 1])
