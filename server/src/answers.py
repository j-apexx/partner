"""Answer generation: "what should I say?" -> streamed text.

The shape mirrors ``captions.py``: a Protocol, one implementation, and a ``build_*`` factory
that degrades to ``None`` rather than failing, because answers are an enhancement and a
missing API key must not stop the server transcribing.

The server deliberately holds no conversation state. The client sends its own system prompt
and its own assembled transcript with every ask, so this module is a pure function of its
arguments: prompt in, text out.

Groq, OpenRouter and Gemini all expose the OpenAI chat-completions dialect, so one engine
drives all three and the choice is a base URL plus a model name.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Iterable
from typing import Protocol

import httpx

logger = logging.getLogger(__name__)

#: Providers this engine can drive. Kept here rather than imported from `config` so the
#: module stays usable (and testable) without a Settings object.
ANSWER_PROVIDER_NAMES = ("groq", "openrouter", "gemini")

#: Framing for the user turn. Not instructional -- what to say lives in the client's prompt
#: and how to shape it lives in OUTPUT_CONTRACT below.
TRANSCRIPT_PREAMBLE = 'Interview transcript so far. "You" is me; "They" is the interviewer.\n\n'

ASK_SUFFIX = "\n\nWhat should I say?"

#: Appended to every system prompt, after the caller's own. The answer is read aloud off a
#: terminal, seconds after it appears and with somebody waiting, so its *shape* belongs to
#: the medium rather than to the caller: markdown, tables and emoji are unreadable out loud,
#: and a client prompt must not be able to opt out of that. What role the candidate is
#: interviewing for stays the client's business -- see SYSTEM_PROMPT in client_cli.
OUTPUT_CONTRACT = """\
Formatting rules, which override any conflicting instruction above:

Reply with only the words I should say, as plain speakable sentences, in the first person.
Nothing else: no preamble, no sign-off, no explanation of your answer, no restating of the
question, no mention of the transcript or of being a model.

Use no formatting of any kind. No markdown, no asterisks for bold or italic, no backticks, no
code fences, no headings, no tables, no numbered or bulleted lists, no bullet glyphs (-, *),
no emoji or decorative symbols, no square-bracket annotations.

Write what a person would actually say out loud. Expand symbols into words where speech needs
it: say "about 30 percent" rather than "~30%". Keep it under 90 words and under four
sentences. Put each sentence on its own line, so I can find my place at a glance."""


def compose_system_prompt(role_prompt: str) -> str:
    """The caller's role prompt, then the output contract.

    The contract goes last on purpose: the closing instruction is the one a model weights
    most heavily, so a client prompt that asks for bullet points loses to it rather than
    fighting it.
    """
    return f"{role_prompt.strip()}\n\n{OUTPUT_CONTRACT}"


class AnswerError(RuntimeError):
    """A failure the candidate should be told about, with a short stable code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class AnswerEngine(Protocol):
    @property
    def description(self) -> str: ...

    #: A plain `def`, not `async def`. An `async def` containing `yield` is a function that
    #: *returns* an async generator, so the protocol member has to be a def returning an
    #: AsyncIterator. Declaring it `async def` would force every implementation to build and
    #: return an iterator instead of simply being a generator.
    #: ``outcome``, when given, is filled in with the provider's ``finish_reason`` so the
    #: caller can tell a complete answer from one truncated by the token cap.
    def stream(
        self, *, system_prompt: str, transcript: str, outcome: dict | None = None
    ) -> AsyncIterator[str]: ...

    #: Async, unlike Transcriber.shutdown and CaptionEngine.shutdown, because closing an
    #: httpx.AsyncClient is. The lifespan hook that calls it is already a coroutine.
    async def shutdown(self) -> None: ...


def parse_sse_delta(line: str) -> tuple[str | None, str | None]:
    """Pull answer text out of one line of an OpenAI-style SSE stream.

    Returns ``(text, finish_reason)``. Both ``None`` means "nothing here, keep reading";
    a ``finish_reason`` of ``""`` is the sentinel for the provider's ``data: [DONE]``.

    Never raises. A stream carries event separators, keepalive comments, fields we do not
    care about, a usage-only final chunk with an empty ``choices`` array, and -- from some
    providers under load -- the occasional truncated line. Any of those killing an answer
    mid-sentence would be far worse than skipping it.
    """
    line = line.strip()
    if not line or line.startswith(":") or not line.startswith("data:"):
        return None, None

    payload = line[len("data:") :].strip()
    if payload == "[DONE]":
        return None, ""
    try:
        chunk = json.loads(payload)
    except ValueError:
        logger.debug("skipping unparseable SSE payload: %.120s", payload)
        return None, None
    if not isinstance(chunk, dict):
        return None, None

    choices = chunk.get("choices")
    if not isinstance(choices, list) or not choices:
        return None, None  # usage-only chunk
    choice = choices[0]
    if not isinstance(choice, dict):
        return None, None

    delta = choice.get("delta")
    text = delta.get("content") if isinstance(delta, dict) else None
    finish = choice.get("finish_reason")
    return (text if isinstance(text, str) and text else None), (
        finish if isinstance(finish, str) and finish else None
    )


def sse_deltas(lines: Iterable[str]) -> Iterable[tuple[str | None, str | None]]:
    """``parse_sse_delta`` over an iterable, for tests and offline parsing."""
    for line in lines:
        yield parse_sse_delta(line)


class OpenAICompatibleAnswerEngine:
    """Streams chat completions from any OpenAI-compatible endpoint."""

    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        provider: str = "provider",
        temperature: float = 0.3,
        max_tokens: int = 400,
        connect_timeout_s: float = 5.0,
        stall_timeout_s: float = 10.0,
        retries: int = 1,
        reasoning_effort: str = "",
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._reasoning_effort = reasoning_effort
        self._api_key = api_key
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._model = model
        self._provider = provider
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._retries = max(0, retries)
        self._transport = transport
        self._timeout = httpx.Timeout(
            connect=connect_timeout_s, read=stall_timeout_s, write=5.0, pool=5.0
        )
        self._http: httpx.AsyncClient | None = None
        self._lock = asyncio.Lock()

    @property
    def description(self) -> str:
        return f"{self._provider}:{self._model}"

    @property
    def model(self) -> str:
        return self._model

    async def _client(self) -> httpx.AsyncClient:
        """Build the pooled client lazily, inside the running loop.

        Not in __init__: ``create_app()`` runs before uvicorn's loop exists, and the test
        client spins a fresh loop per test, so a connection pool bound at construction time
        would be bound to the wrong loop. Pooled rather than per-request because a TLS
        handshake to a remote provider is ~100ms, a fifth of the whole latency budget.
        """
        async with self._lock:
            if self._http is None:
                self._http = httpx.AsyncClient(
                    timeout=self._timeout,
                    limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
                    transport=self._transport,
                )
            return self._http

    def _body(self, system_prompt: str, transcript: str) -> dict:
        body = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": TRANSCRIPT_PREAMBLE + transcript + ASK_SUFFIX},
            ],
            "stream": True,
            "temperature": self._temperature,
            # `max_tokens` is deprecated in the OpenAI-compatible dialect.
            "max_completion_tokens": self._max_tokens,
            "top_p": 1,
        }
        # Only when set: a non-reasoning model rejects the parameter outright.
        if self._reasoning_effort:
            body["reasoning_effort"] = self._reasoning_effort
        return body

    async def stream(
        self, *, system_prompt: str, transcript: str, outcome: dict | None = None
    ) -> AsyncIterator[str]:
        body = self._body(system_prompt, transcript)
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        client = await self._client()

        emitted = False
        attempt = 0
        while True:
            try:
                async with client.stream("POST", self._url, json=body, headers=headers) as response:
                    if response.status_code >= 400:
                        # Mandatory before touching .text: reading a streaming response's
                        # body lazily raises ResponseNotRead.
                        await response.aread()
                        raise self._error(response)
                    async for line in response.aiter_lines():
                        text, finish = parse_sse_delta(line)
                        if text:
                            emitted = True
                            yield text
                        if finish is not None:
                            # "" is the [DONE] sentinel and says nothing about why it ended.
                            if outcome is not None and finish:
                                outcome["finish_reason"] = finish
                            return
                    return
            except (httpx.TransportError, AnswerError) as exc:
                if self._drop_reasoning_effort(exc, body):
                    # The model does not take the parameter. Shed it and go again rather
                    # than report a 400 the operator can do nothing useful about.
                    logger.warning(
                        "%s rejected reasoning_effort for %s; retrying without it",
                        self._provider,
                        self._model,
                    )
                    continue
                # Retry only while nothing has been shown. A silent retry after the candidate
                # has started reading would rewrite text mid-answer, and a 4xx will not fix
                # itself however many times we ask.
                if emitted or attempt >= self._retries or not self._retryable(exc):
                    raise self._wrap(exc) from exc
                attempt += 1
                logger.warning("answer attempt %d failed (%s); retrying once", attempt, exc)

    @staticmethod
    def _drop_reasoning_effort(exc: BaseException, body: dict) -> bool:
        """True once, when the 400 we just got was specifically about this parameter.

        Narrow on purpose: it matches the provider's own complaint and mutates `body`, so it
        cannot loop, and it does not weaken the rule that 4xx is otherwise not retried.
        """
        if "reasoning_effort" not in body:
            return False
        if not isinstance(exc, AnswerError) or exc.code != "answer_bad_request":
            return False
        if "reasoning_effort" not in str(exc):
            return False
        del body["reasoning_effort"]
        return True

    @staticmethod
    def _retryable(exc: BaseException) -> bool:
        if isinstance(exc, AnswerError):
            return exc.code == "answer_upstream"
        return isinstance(exc, httpx.TransportError)

    def _wrap(self, exc: BaseException) -> AnswerError:
        if isinstance(exc, AnswerError):
            return exc
        if isinstance(exc, httpx.ReadTimeout):
            return AnswerError("answer_stalled", f"{self._provider} stopped sending mid-answer")
        if isinstance(exc, httpx.ConnectTimeout | httpx.ConnectError):
            return AnswerError("answer_timeout", f"could not reach {self._provider}")
        return AnswerError("answer_upstream", f"{self._provider} request failed: {exc}")

    def _error(self, response: httpx.Response) -> AnswerError:
        status = response.status_code
        detail = self._detail(response)
        logger.debug("answer provider returned %d: %.400s", status, response.text)
        if status in (401, 403):
            return AnswerError("answer_auth", f"{self._provider} rejected the API key ({status})")
        if status == 429:
            retry_after = response.headers.get("Retry-After")
            suffix = f", retry in {retry_after}s" if retry_after else ""
            return AnswerError(
                "answer_rate_limited", f"{self._provider} rate limited the request{suffix}"
            )
        if status in (400, 404):
            return AnswerError(
                "answer_bad_request",
                f"{self._provider} rejected model {self._model!r}"
                f" -- check MS_ANSWER_MODEL ({detail})",
            )
        return AnswerError("answer_upstream", f"{self._provider} returned {status} ({detail})")

    @staticmethod
    def _detail(response: httpx.Response) -> str:
        try:
            payload = response.json()
        except ValueError:
            return response.text[:200].strip() or "no detail"
        error = payload.get("error") if isinstance(payload, dict) else None
        if isinstance(error, dict):
            return str(error.get("message") or error)[:200]
        return str(error or payload)[:200]

    async def shutdown(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None


def build_answer_engine(settings) -> AnswerEngine | None:
    """The engine named by ``MS_ANSWER_PROVIDER``, or None when answers are unavailable.

    Degrades rather than failing, like the caption engine: a server with no API key is still
    perfectly capable of transcribing, and should start.
    """
    provider = settings.answer_provider
    if provider == "off":
        return None
    if provider not in ANSWER_PROVIDER_NAMES:
        raise ValueError(f"unknown MS_ANSWER_PROVIDER {provider!r}")

    base_url, api_key, model = settings.answer_provider_config()
    if not api_key:
        logger.warning(
            "no API key for answer provider %s -- answers are off. Set MS_%s_API_KEY, or "
            "MS_ANSWER_PROVIDER=off to silence this.",
            provider,
            provider.upper(),
        )
        return None

    return OpenAICompatibleAnswerEngine(
        api_key=api_key,
        base_url=base_url,
        model=model,
        provider=provider,
        temperature=settings.answer_temperature,
        max_tokens=settings.answer_max_tokens,
        connect_timeout_s=settings.answer_connect_timeout_s,
        stall_timeout_s=settings.answer_stall_timeout_s,
        retries=settings.answer_retries,
        reasoning_effort=settings.answer_reasoning_effort,
    )
