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
import copy
import json
import logging
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from answers import AnswerError, OpenAICompatibleAnswerEngine
from keypool import KeyPool
from runtime import LlmRuntime

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

#: The longest a rate-limited call waits before trying again, whatever the provider says.
RATE_LIMIT_MAX_WAIT_S = 90.0

#: Failures a wait can fix, as long as the pool still has a key that is not spent: with several
#: keys, the last one tried may be out for the day while another is only out for the minute.
_WAITABLE = frozenset({"answer_rate_limited", "answer_quota"})

#: Called with each piece of a reply as it streams, for the live view.
OnText = Callable[[str], Awaitable[None] | None]


class CoachModelError(RuntimeError):
    """A coach call that could not be completed. ``code`` is stable, the message is not."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(slots=True)
class Usage:
    """What the coach has spent on its own model, in characters: the providers this runs on
    do not all report tokens on a stream, and characters are honest about what was sent."""

    calls: int = 0
    sent_chars: int = 0
    received_chars: int = 0
    failures: int = 0

    def to_json(self) -> dict:
        return {
            "calls": self.calls,
            "sent_chars": self.sent_chars,
            "received_chars": self.received_chars,
            "failures": self.failures,
        }

    @classmethod
    def from_json(cls, data: dict | None) -> Usage:
        data = data or {}
        return cls(
            calls=int(data.get("calls", 0)),
            sent_chars=int(data.get("sent_chars", 0)),
            received_chars=int(data.get("received_chars", 0)),
            failures=int(data.get("failures", 0)),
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


@dataclass(slots=True)
class CoachLlm:
    """The coach's model, over one provider's engine."""

    engine: _Engine
    timeout_s: float
    usage: Usage = field(default_factory=Usage)
    #: The provider's keys, to ask how long until one is free and whether all are spent.
    pool: KeyPool | None = None
    #: Seconds to wait before each retry of a rate-limited call, when neither the pool nor the
    #: provider knows better (they usually do, and that is used instead, up to
    #: ``RATE_LIMIT_MAX_WAIT_S``). A run is a background job: waiting out a free-tier minute
    #: beats failing a phase over it, and a burst of judgments can need a few minutes.
    rate_limit_waits: tuple[float, ...] = (20.0, 30.0, 45.0, 60.0, 60.0, 60.0)
    #: Downgraded once per model when the provider refuses structured output, so the next call
    #: does not pay for the same 400.
    _format_mode: str = "json_schema"

    @property
    def description(self) -> str:
        return self.engine.description

    async def aclose(self) -> None:
        await self.engine.shutdown()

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
            response_format = _response_format(schema, self._format_mode)
            parts: list[str] = []
            self.usage.calls += 1
            self.usage.sent_chars += len(system) + len(user)
            try:
                async with asyncio.timeout(self.timeout_s):
                    async for piece in self.engine.complete(
                        system=system, user=user, response_format=response_format, outcome={}
                    ):
                        parts.append(piece)
                        self.usage.received_chars += len(piece)
                        if on_text is not None:
                            maybe = on_text(piece)
                            if maybe is not None:
                                await maybe
            except AnswerError as exc:
                if exc.code == "answer_bad_request" and self._downgrade(exc):
                    continue
                if exc.code in _WAITABLE and waits and not self._spent(exc):
                    wait = self._wait(exc, waits.pop(0))
                    logger.info(
                        "%s limited the coach (%s); waiting %.0fs", self.description, exc.code, wait
                    )
                    await asyncio.sleep(wait)
                    continue
                self.usage.failures += 1
                raise CoachModelError(exc.code, str(exc)) from exc
            except TimeoutError as exc:
                self.usage.failures += 1
                raise CoachModelError(
                    "timeout", f"the coach model took longer than {self.timeout_s:.0f}s"
                ) from exc
            return "".join(parts)

    def _spent(self, exc: AnswerError) -> bool:
        """Whether no wait short of tomorrow will help."""
        if self.pool is not None:
            return self.pool.spent()
        return exc.code != "answer_rate_limited"

    def _wait(self, exc: AnswerError, fallback: float) -> float:
        """How long until a key is worth asking again: the soonest cooldown in the pool, which
        holds each key's own retry delay, else what the provider said, else ``fallback``."""
        ready = self.pool.ready_in() if self.pool is not None else 0.0
        wait = ready or exc.retry_after or fallback
        return min(max(wait, 1.0), RATE_LIMIT_MAX_WAIT_S)

    def _downgrade(self, exc: AnswerError) -> bool:
        """Step down from a schema to JSON mode to nothing, once each, on a 400 about it."""
        message = str(exc).lower()
        if not any(word in message for word in ("response_format", "schema", "json")):
            return False
        if self._format_mode == "json_schema":
            self._format_mode = "json_object"
        elif self._format_mode == "json_object":
            self._format_mode = "none"
        else:
            return False
        logger.warning(
            "%s refused structured output; using %s", self.description, self._format_mode
        )
        return True


def build_coach_model(run: LlmRuntime) -> CoachModel | None:
    """The coach's model under the configuration in force, or ``None`` when it has no key."""
    settings = run.settings
    base_url, keys, model = settings.coach_provider_config()
    pool = run.pools.get(settings.coach_provider)
    if not keys or pool is None or not model:
        return None
    engine = _Engine(
        keys=pool,
        base_url=base_url,
        model=model,
        provider=settings.coach_provider,
        temperature=0.2,
        connect_timeout_s=10.0,
        # A thinking model can say nothing for a long time before its first token.
        stall_timeout_s=settings.coach_timeout_s,
        retries=1,
        # Every key before giving up: a run is a background job, and the key that answers may
        # well be the fifth. The live answers keep their smaller budget, where seconds count.
        key_attempts=len(pool),
        reasoning_effort=settings.coach_reasoning_effort,
        model_setting="coach_model",
    )
    return CoachLlm(engine=engine, timeout_s=settings.coach_timeout_s, pool=pool)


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
