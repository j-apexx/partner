"""Answer generation: "what should I say?" -> streamed text.

The shape mirrors ``captions.py``: a Protocol, one implementation, and ``build_*`` factories
that degrade to ``None`` rather than failing, because answers are an enhancement and a
missing API key must not stop the server transcribing.

Two factories over that one implementation, because an ask is answered in one or two stages: a
small fast *pre-answer* the candidate can start speaking within a couple of seconds, and --
unless the pre-answer reports that it was the whole answer -- the answer proper behind it. The
difference between the two requests is entirely configuration, how much transcript they are
sent, and which output contract gets appended -- `answer_output_contract` or
`answer_quick_output_contract`, both stored settings whose defaults are in `contracts.py`.
See `compose_system_prompt` and `recent_transcript` below.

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
import re
from collections.abc import AsyncIterator, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from contracts import NOTES_HEADING, SCREEN_CONTEXT_LABEL, SCREEN_NOTHING, SCREEN_QUESTION_LABEL
from keypool import KeyPool, Lease, is_key_fault, parse_retry_after
from meeting_protocol import SOURCE_SPEAKER
from transcript import OMISSION_MARKER, SCREEN_TURN_END, SCREEN_TURN_START, label

logger = logging.getLogger(__name__)

#: Providers this engine can drive. Kept here rather than imported from `config` so the
#: module stays usable (and testable) without a Settings object.
ANSWER_PROVIDER_NAMES = ("groq", "openrouter", "gemini")

#: Words providers use when a key has run out of credit rather than out of patience. Matched
#: in the error body of a 429, which is how the OpenAI dialect reports billing exhaustion --
#: see `_error`, and `_KEY_FAULTS` in keypool.py for what the distinction buys.
_QUOTA_MARKERS = ("insufficient_quota", "insufficient_balance", "billing", "credit")


def _is_quota(detail: str) -> bool:
    lowered = detail.lower()
    return any(marker in lowered for marker in _QUOTA_MARKERS)


#: How a provider says it serves no one from where this server is (Gemini's free tier, from
#: a region it does not cover). No key, model or retry fixes that; another provider does.
_REGION_MARKERS = (
    "location is not supported",
    "not available in your country",
    "unsupported_country",
)


def _is_region(detail: str) -> bool:
    lowered = detail.lower()
    return any(marker in lowered for marker in _REGION_MARKERS)


_TOO_LARGE = re.compile(r"Limit\s+(\d+),\s*Requested\s+(\d+)", re.IGNORECASE)

#: Groq's daily caps, in its 429: "... on tokens per day (TPD): Limit 200000, Used 199912,
#: Requested 2345. Please try again in 25m5.3s." Requests per day name a request count; tokens
#: per day do not, so the key pool works out what that is in requests (see
#: `KeyPool.report_failure`).
_DAY_LIMIT = re.compile(r"per day \((TPD|RPD)\):\s*Limit\s+(\d+)", re.IGNORECASE)


def too_large_numbers(message: str) -> tuple[int, int] | None:
    """``(limit, requested)`` tokens from a "request too large" refusal, when it says.

    Groq's reads "Request too large for model ... on tokens per minute (TPM): Limit 8000,
    Requested 8696": a request bigger than a whole minute's allowance, which no wait and no
    other key on the same tier will ever accept. The numbers say how much smaller to make it.
    """
    match = _TOO_LARGE.search(message)
    if match is None:
        return None
    limit, requested = int(match.group(1)), int(match.group(2))
    return (limit, requested) if 0 < limit < requested else None


def _json_or_none(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        return None


def _error_object(payload: Any) -> dict | None:
    """The ``error`` object of a provider's error body. Gemini's OpenAI-compatible endpoint
    wraps it in a one-element list; everyone else sends it bare."""
    if isinstance(payload, list) and payload:
        payload = payload[0]
    if isinstance(payload, dict) and isinstance(payload.get("error"), dict):
        return payload["error"]
    return None


def _seconds(value: Any) -> float | None:
    """A protobuf duration such as ``"37s"`` or ``"1.5s"`` as seconds."""
    if not isinstance(value, str) or not value.endswith("s"):
        return None
    try:
        return max(0.0, float(value[:-1]))
    except ValueError:
        return None


def google_quota(payload: Any) -> tuple[str | None, float | None, int | None]:
    """Which Google limit a 429 hit, and when Google says to come back.

    Gemini words every 429 the same way -- "You exceeded your current quota, please check your
    plan and billing details" -- whether the key went too fast this minute or used up its day.
    Only the structured details tell them apart: a ``QuotaFailure`` whose ``quotaId`` names the
    window, and a ``RetryInfo`` with the delay. Read by the word "billing" alone, a per-minute
    limit looked like a spent account and benched the key for fifteen minutes.

    Returns ``("day" | "minute" | "none" | None, delay, daily_limit)``. ``"none"`` is a limit
    of zero: this model has no free quota on this key at all, which no wait fixes. ``None`` is
    not a Google quota error, or one without details. ``daily_limit`` is the daily quota's
    ``quotaValue`` -- requests per project per day -- when that is the one hit.
    """
    error = _error_object(payload)
    if error is None:
        return None, None, None
    window: str | None = None
    delay: float | None = None
    daily_limit: int | None = None
    for detail in error.get("details") or ():
        if not isinstance(detail, dict):
            continue
        kind = str(detail.get("@type", ""))
        if kind.endswith("RetryInfo"):
            delay = _seconds(detail.get("retryDelay"))
        elif kind.endswith("QuotaFailure"):
            for violation in detail.get("violations") or ():
                quota_id = str((violation or {}).get("quotaId", "")).lower()
                if "perday" in quota_id:
                    window = "day"
                    if "request" in quota_id:
                        try:
                            daily_limit = int((violation or {}).get("quotaValue") or 0) or None
                        except (TypeError, ValueError):
                            daily_limit = None
                elif window is None and ("perminute" in quota_id or "persecond" in quota_id):
                    window = "minute"
    if window is None and error.get("status") == "RESOURCE_EXHAUSTED":
        # No details to go by: a rate limit is the common case, and the one that lifts.
        window = "minute"
    if window is not None and re.search(r"\blimit: 0\b", str(error.get("message", ""))):
        window = "none"
    return window, delay, daily_limit


#: Framing for the user turn. Not instructional -- what to say lives in the client's prompt
#: and how to shape it lives in the output contract (see compose_system_prompt below).
TRANSCRIPT_PREAMBLE = 'Interview transcript so far. "You" is me; "They" is the interviewer.\n\n'

#: What the user turn ends with when the candidate pressed the ask key: answer the
#: interviewer's open question. A question the candidate typed replaces it (see `user_turn`).
ASK_SUFFIX = "\n\nWhat should I say?"

#: Introduces a typed question in the user turn; the output contracts refer to it by these words.
TYPED_QUESTION_LABEL = "My question, typed just now:"

#: Longest question a candidate may type. Generous for a sentence or two, and small enough
#: that it can never crowd the transcript out of the request.
MAX_QUESTION_CHARS = 2000


#: Introduces what the vision model read off the candidate's screen, in the answer proper's
#: user turn only. The output contract refers to it by these words.
SCREEN_LABEL = "What is on my screen right now:"

#: Longest screen analysis the answer proper is given. A cap on the vision model's output
#: already bounds it; this is the backstop, so a runaway reply cannot crowd out the transcript.
#: Room for a reading of several screenshots (see `Session._analyse_screen`), which is several
#: screens of code or diagram.
MAX_SCREEN_CHARS = 32000

#: How much more time each screenshot past the first adds to a screen ask's two waits, as a
#: share of the one-screenshot time: for the upload to arrive (`screen_wait_s`) and for the
#: vision model to read them (`screen_timeout_s`). Its token cap grows by a whole
#: `screen_max_tokens` per screenshot instead, up to SCREEN_READ_MAX_TOKENS, since each one can
#: be a full screen of code to copy.
SCREEN_EXTRA_TIME_SHARE = 0.5
SCREEN_READ_MAX_TOKENS = 8192


def screen_scale(count: int) -> float:
    """What a screen ask's waits are multiplied by, for ``count`` screenshots."""
    return 1.0 + SCREEN_EXTRA_TIME_SHARE * max(0, count - 1)


def user_turn(
    transcript: str,
    question: str | None = None,
    screen: str | None = None,
    note: str | None = None,
) -> str:
    """The user message: the transcript, what is on screen, then what is being asked of it.

    Usually the last part is ASK_SUFFIX. A question the candidate typed goes there instead,
    under TYPED_QUESTION_LABEL, which the output contracts name. The label is not decoration:
    sent bare at the end of a long transcript, a typed question was answered or ignored at
    random -- measured against both stages -- because it reads like one more line of the
    conversation.

    ``screen`` is the screen analysis, given to the answer proper only. It goes between the
    transcript and the question so the question stays the last thing the model reads.

    ``note`` is a reminder that follows the question, for the pre-answer only (see
    QUICK_SCREEN_NOTE): next to the question is the one place the small model reliably obeys.
    """
    question = (question or "").strip()
    suffix = f"\n\n{TYPED_QUESTION_LABEL} {question}" if question else ASK_SUFFIX
    screen = (screen or "").strip()
    middle = f"\n\n{SCREEN_LABEL}\n{screen[:MAX_SCREEN_CHARS]}" if screen else ""
    note = (note or "").strip()
    after = f"\n\n{note}" if note else ""
    return TRANSCRIPT_PREAMBLE + transcript + middle + suffix + after


def screen_user_content(
    images: str | Sequence[str], context: str | None = None, question: str | None = None
) -> list[dict]:
    """The vision request's user message: an optional transcript tail, an optional typed
    question, then the screenshots.

    ``images`` is one data URL or several, in the order they were taken; several are numbered,
    so the reading can say which one each part came from. The transcript tail, when there is
    one, is labelled as a pointer to the right part of the screen (SCREEN_CONTEXT_LABEL) so the
    vision model does not take it as a question to answer. So is the question the candidate
    typed (SCREEN_QUESTION_LABEL).
    """
    shots = [images] if isinstance(images, str) else list(images)
    parts = []
    context = (context or "").strip()
    if context:
        parts.append(f"{SCREEN_CONTEXT_LABEL}\n\n{context}")
    question = (question or "").strip()
    if question:
        parts.append(f"{SCREEN_QUESTION_LABEL}\n\n{question}")
    if len(shots) == 1:
        parts.append("The screenshot:")
        text = "\n\n".join(parts)
        return [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": shots[0]}},
        ]
    parts.append(f"{len(shots)} screenshots, in the order they were taken.")
    content: list[dict] = [{"type": "text", "text": "\n\n".join(parts)}]
    for number, image in enumerate(shots, start=1):
        content.append({"type": "text", "text": f"Screenshot {number}:"})
        content.append({"type": "image_url", "image_url": {"url": image}})
    return content


def screen_text(analysis: str) -> str | None:
    """What of a screen analysis goes into the answer's prompt: None for NOTHING or blank."""
    text = analysis.strip()
    if not text or text.strip(" .!\"'*`").upper() == SCREEN_NOTHING:
        return None
    return text


def compose_system_prompt(role_prompt: str, contract: str, *, brief: str) -> str:
    """The server's brief, then the client's notes for this interview, then the contract.

    The brief (``answer_brief``) is what every answer is for, the same for every interview;
    the client's text is only what is particular to this one -- the role, the company, the
    job description -- and goes under NOTES_HEADING so it reads as facts rather than as a
    second set of rules. The contract goes last on purpose: the closing instruction is the one
    a model weights most heavily, so a client prompt that asks for bullet points loses to it
    rather than fighting it. That ordering is the whole mechanism, which is why composition
    happens here -- in the server, for every engine -- rather than being left to the client.

    One function for both stages. The brief and the notes are identical either way; only the
    contract differs, and which one that is belongs to the caller: the answer proper passes
    ``answer_output_contract`` and the pre-answer ``answer_quick_output_contract`` (see
    Session._run_primary and Session._run_quick). Passed in rather than defaulted here, so
    every part is resolved from the settings and from nowhere else.

    A blank part is left out, heading and all -- an allowed configuration for the brief and
    the contract, and an unguarded one for the contract; see contracts.py.
    """
    brief = brief.strip()
    role_prompt = role_prompt.strip()
    notes = f"{NOTES_HEADING}\n\n{role_prompt}" if role_prompt and brief else role_prompt
    return "\n\n".join(part for part in (brief, notes, contract.strip()) if part)


#: The pre-answer's two possible verdicts on whether the answer proper is needed, emitted as
#: its own first line and stripped before any text reaches the client. Constants rather than
#: literals because the pre-answer contract asks for exactly these words, and a parser that
#: drifts from the prompt is a parser that silently never fires again. They are the one part of
#: that contract this module knows: an operator who edits `answer_quick_output_contract` into
#: something that no longer asks for a verdict gets no verdict, and so always gets the answer
#: proper -- the safe direction. See contracts.py.
VERDICT_COMPLETE = "COMPLETE"
VERDICT_MORE = "MORE"

_VERDICTS = {VERDICT_COMPLETE.lower(): True, VERDICT_MORE.lower(): False}

#: How far into the stream to keep looking for the end of the first line. The longest verdict
#: is 8 characters; the rest is room for the punctuation and emphasis a model adds unbidden.
#: Past this with no newline in sight there is no verdict line to find -- the model is already
#: writing the bridge -- and holding bytes back any longer would cost this stage the one thing
#: it has.
_VERDICT_SCAN_CHARS = 16

#: Marks a transcript whose oldest turns were dropped, so the model knows it is looking at the
#: tail of a longer conversation rather than the start of a short one.
#:
#: Defined in `transcript.py`, which is the module that renders the text this one trims, and
#: aliased here under the name it has always had. Still duplicated in the *client*, at
#: `client_cli/src/transcript.py` -- the two applications never import each other (only
#: `protocol` does), and a prompt convention is not wire format.
TRANSCRIPT_OMITTED_MARKER = OMISSION_MARKER


def recent_transcript(transcript: str, *, max_chars: int) -> str:
    """The tail of a transcript, whole turns only, for the pre-answer stage.

    The bridge is answering the *last* turn, so it needs the question and the shape of the
    exchange around it and nothing more -- while the answer proper reasons over the interview
    and is given all of it. Every character sent here is paid for in time to first token out of
    a two-second budget, and a short window also makes the stage usable against a model with a
    small context.

    The rendered transcript is one line per merged turn with the live "(still speaking)"
    question last, so keeping whole lines from the end is both faithful to that structure and
    keeps the part that matters. A screen reading is the exception, a fenced block of lines,
    and is kept or dropped whole. ``max_chars`` of 0 or less means no trim.
    """
    if max_chars <= 0 or len(transcript) <= max_chars:
        # Byte-identical, and in particular unmarked: a transcript that fits was not trimmed,
        # whatever the client may already have done to it before sending it.
        return transcript

    kept: list[str] = []
    budget = max_chars - len(TRANSCRIPT_OMITTED_MARKER) - 1
    for unit in reversed(_transcript_units(transcript.split("\n"))):
        if unit == [TRANSCRIPT_OMITTED_MARKER]:
            # The client's own marker. Dropped here and re-added below, so there is never more
            # than one and it never ends up in the middle.
            continue
        cost = sum(len(line) + 1 for line in unit)
        if kept and cost > budget:
            break
        if not kept and cost > budget:
            if unit[0] == SCREEN_TURN_START:
                # A screen reading cut in half is worse than none, and the lines before it
                # still hold the question.
                continue
            # One turn longer than the whole budget -- consecutive turns get merged into a
            # single paragraph, so this is reachable. Keep its tail: that is where the question
            # is, and half a question beats none.
            kept.append(unit[0][-budget:] if budget > 0 else "")
            break
        budget -= cost
        kept.extend(reversed(unit))
    return "\n".join([TRANSCRIPT_OMITTED_MARKER, *reversed(kept)])


#: How the interviewer's lines start in a rendered transcript: "They: ..." for a finished turn,
#: "They (still speaking): ..." for the live one.
_INTERVIEWER_PREFIXES = (f"{label(SOURCE_SPEAKER)}:", f"{label(SOURCE_SPEAKER)} (still speaking):")


def interviewer_lines(transcript: str, *, max_chars: int) -> str | None:
    """The interviewer's latest lines, whole and in order, within ``max_chars`` -- or None.

    For the vision model, to point it at the part of the screen the interviewer is talking
    about. Only their lines: the candidate's own words and earlier screen readings say little
    about which part of the screen matters now, and cost the vision model time. Newest first
    until the budget runs out; a single line longer than the budget keeps its end, where the
    question is.
    """
    if max_chars <= 0:
        return None
    kept: list[str] = []
    budget = max_chars
    for unit in reversed(_transcript_units(transcript.split("\n"))):
        line = unit[0]
        if len(unit) != 1 or not line.startswith(_INTERVIEWER_PREFIXES):
            continue
        if len(line) + 1 > budget:
            if not kept:
                kept.append(line[-max_chars:])
            break
        budget -= len(line) + 1
        kept.append(line)
    return "\n".join(reversed(kept)) or None


def _transcript_units(lines: list[str]) -> list[list[str]]:
    """A rendered transcript's lines grouped into turns: one line each, except that a screen
    reading is its fenced block, start to end. An unclosed fence runs to the end."""
    units: list[list[str]] = []
    block: list[str] | None = None
    for line in lines:
        if block is not None:
            block.append(line)
            if line == SCREEN_TURN_END:
                units.append(block)
                block = None
        elif line == SCREEN_TURN_START:
            block = [line]
        else:
            units.append([line])
    if block is not None:
        units.append(block)
    return units


@dataclass(frozen=True, slots=True)
class QuickVerdict:
    """What the pre-answer's first line said, and what is left of it to say out loud."""

    #: True for COMPLETE, False for MORE, None when there was no verdict line at all. None is
    #: not an error: an older prompt, a model that ignored the instruction, and a stream that
    #: died inside its first line all land here, and all three mean "run the answer proper".
    complete: bool | None
    #: Everything safe to send: the prefix with the verdict line removed.
    text: str


def take_quick_verdict(prefix: str, *, final: bool = False) -> QuickVerdict | None:
    """Pull the verdict line off the front of a pre-answer stream.

    ``None`` means *undecided, feed me more*: the first line has not finished arriving, and
    nothing may be emitted yet.  Any other result is final for this ask.

    Decides as early as it possibly can, because every byte held here is a byte the candidate
    is not reading: the moment the prefix contains a newline, or the moment it is longer than
    any verdict could be. ``final`` says the stream has ended, so there will be no newline and
    the decision has to be made on what arrived -- without it, a model that wrote ``COMPLETE``
    and then said nothing at all would leave the word itself on screen as the bridge.

    One known leak, deliberately not fixed: a model that writes the verdict and the text on the
    *same* line gets no verdict (so the answer proper runs, which is the safe direction) but the
    word itself reaches the screen. Stripping a bare leading ``MORE`` with no newline after it
    would mangle a legitimate "More than anything, I care about latency." -- a worse trade.
    """
    head = prefix.lstrip()
    line, newline, rest = head.partition("\n")
    if not newline and not final and len(head) <= _VERDICT_SCAN_CHARS:
        return None
    verdict = _VERDICTS.get(_normalise_verdict(line))
    if verdict is None:
        return QuickVerdict(None, head)
    return QuickVerdict(verdict, rest.lstrip("\n"))


def _normalise_verdict(line: str) -> str:
    """One first line, reduced to something an *exact* allowlist can match.

    Tolerant of what a model adds unbidden -- case, a full stop, bold asterisks, a "Verdict:"
    label -- and of nothing else. The allowlist stays exact, so a first line that merely
    *starts* with "more" is bridge text and is left exactly as it was written.
    """
    key = line.strip().strip("*_`\"'")
    label, colon, rest = key.partition(":")
    if colon and label.strip().lower() in ("verdict", "status"):
        key = rest
    return key.strip(" \t.,:;!?-*_`\"'").lower()


class AnswerError(RuntimeError):
    """A failure the candidate should be told about, with a short stable code."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        #: The HTTP status behind it, when there was one, and the provider's `Retry-After` in
        #: seconds. Carried as fields rather than left in the message because the key pool has
        #: to classify this failure and cool a key for the right length of time, and parsing
        #: that back out of English prose is not a thing to build.
        status: int | None = None,
        retry_after: float | None = None,
        #: Requests per key per day, when the provider said that is the limit hit.
        daily_limit: int | None = None,
        #: The limit hit is a daily one (Groq's tokens or requests per day), even when it is
        #: not given in requests.
        day_window: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status = status
        self.retry_after = retry_after
        self.daily_limit = daily_limit
        self.day_window = day_window


class AnswerEngine(Protocol):
    @property
    def description(self) -> str: ...

    #: A plain `def`, not `async def`. An `async def` containing `yield` is a function that
    #: *returns* an async generator, so the protocol member has to be a def returning an
    #: AsyncIterator. Declaring it `async def` would force every implementation to build and
    #: return an iterator instead of simply being a generator.
    #: ``outcome``, when given, is filled in with the provider's ``finish_reason`` so the
    #: caller can tell a complete answer from one truncated by the token cap.
    #: ``question`` is what the candidate typed, sent in place of "What should I say?"; None
    #: or blank means the ask key was pressed. ``screen`` is what was read off the candidate's
    #: screen, for the answer proper only. ``note`` follows the question, for the pre-answer
    #: only. See `user_turn`.
    def stream(
        self,
        *,
        system_prompt: str,
        transcript: str,
        question: str | None = None,
        screen: str | None = None,
        note: str | None = None,
        outcome: dict | None = None,
    ) -> AsyncIterator[str]: ...

    #: Async, unlike Transcriber.shutdown and CaptionEngine.shutdown, because closing an
    #: httpx.AsyncClient is. The lifespan hook that calls it is already a coroutine.
    async def shutdown(self) -> None: ...


class ScreenEngine(Protocol):
    """Reads a screenshot into text. The same engine class as the answers, asked differently."""

    @property
    def description(self) -> str: ...

    def read_image(
        self,
        *,
        system_prompt: str,
        images: Sequence[str],
        context: str | None = None,
        question: str | None = None,
        max_tokens: int | None = None,
        outcome: dict | None = None,
    ) -> AsyncIterator[str]: ...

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
        #: This provider's keys, with their health. A pool rather than a key because one ask
        #: may try more than one of them, and because both answer stages share the pool for a
        #: given provider -- a limit the pre-answer ran into is one the answer proper should
        #: not walk straight back into. See keypool.py.
        keys: KeyPool,
        base_url: str,
        model: str,
        provider: str = "provider",
        temperature: float = 0.3,
        max_tokens: int | None = None,
        connect_timeout_s: float = 5.0,
        stall_timeout_s: float = 10.0,
        retries: int = 1,
        #: Distinct keys one ask may spend. Separate from `retries` on purpose: that re-sends
        #: to the *same* key after a transient fault, this moves to another key after a
        #: key-specific one, and neither substitutes for the other.
        key_attempts: int = 3,
        reasoning_effort: str = "",
        #: Which setting an operator has to edit when the provider rejects ``model``. Named
        #: rather than hard-coded because two stages each have their own.
        model_setting: str = "answer_model",
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._reasoning_effort = reasoning_effort
        self._model_setting = model_setting
        self._keys = keys
        self._key_attempts = max(1, key_attempts)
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

    def _body(
        self, system_prompt: str, user_content: str | list[dict], *, max_tokens: int | None = None
    ) -> dict:
        body = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "stream": True,
            "temperature": self._temperature,
            "top_p": 1,
        }
        # Only when configured. Omitted, the provider applies the model's own output ceiling,
        # which beats any number we could guess here: a cap is shared with hidden reasoning, so
        # a snug one truncates mid-sentence or eats the whole answer. (`max_tokens` is the
        # deprecated spelling in this dialect; newer endpoints reject it.)
        if max_tokens or self._max_tokens:
            body["max_completion_tokens"] = max_tokens or self._max_tokens
        # Only when set: a non-reasoning model rejects the parameter outright.
        if self._reasoning_effort:
            body["reasoning_effort"] = self._reasoning_effort
        return body

    def _headers(self, api_key: str) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }

    def stream(
        self,
        *,
        system_prompt: str,
        transcript: str,
        question: str | None = None,
        screen: str | None = None,
        note: str | None = None,
        outcome: dict | None = None,
    ) -> AsyncIterator[str]:
        body = self._body(system_prompt, user_turn(transcript, question, screen, note))
        return self._stream_body(body, outcome)

    def read_image(
        self,
        *,
        system_prompt: str,
        images: Sequence[str],
        context: str | None = None,
        question: str | None = None,
        max_tokens: int | None = None,
        outcome: dict | None = None,
    ) -> AsyncIterator[str]:
        """Stream what the model reads off the screenshots (data URLs, in the order taken),
        read together in one request. ``max_tokens`` replaces the engine's cap for this read:
        several screenshots need room for several screens of text. See ScreenEngine."""
        body = self._body(
            system_prompt, screen_user_content(images, context, question), max_tokens=max_tokens
        )
        return self._stream_body(body, outcome)

    async def _stream_body(self, body: dict, outcome: dict | None) -> AsyncIterator[str]:
        client = await self._client()

        emitted = False
        attempt = 0
        #: Keys already spent on this ask, so a failover never hands back the one that just
        #: failed, and so the error we give up with can say how many were tried.
        tried: set[str] = set()
        lease = self._keys.acquire(model=self._model)
        if lease is None:
            # Only reachable if the pool was emptied under a live engine; the factory refuses
            # to build one with no keys at all.
            raise AnswerError(
                "answer_auth", f"no {self._keys.provider} API key is configured any more"
            )

        while True:
            tried.add(lease.fingerprint)
            try:
                async with client.stream(
                    "POST", self._url, json=body, headers=self._headers(lease.key)
                ) as response:
                    if response.status_code >= 400:
                        # Mandatory before touching .text: reading a streaming response's
                        # body lazily raises ResponseNotRead.
                        await response.aread()
                        raise self._error(response)
                    # The provider accepted the key. Anything that goes wrong from here is the
                    # request's fault or the provider's, not this key's, so clear its failure
                    # count now rather than at the end of a stream we might not reach.
                    self._keys.report_ok(lease)
                    if outcome is not None:
                        # Which key answered, for the record. The fingerprint, never the key --
                        # and reported here rather than returned, because by the time a caller
                        # could look there may have been a failover it knows nothing about.
                        outcome["key_fingerprint"] = lease.fingerprint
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
                # This key, specifically, is spent: cool it and try the next one. Not a retry
                # -- it does not spend the retry budget, because the request was fine and the
                # key was not, which is also why this is checked first.
                nxt = self._failover(exc, lease, tried=tried, emitted=emitted)
                if nxt is not None:
                    lease = nxt
                    continue
                # Retry only while nothing has been shown. A silent retry after the candidate
                # has started reading would rewrite text mid-answer, and a 4xx will not fix
                # itself however many times we ask.
                if emitted or attempt >= self._retries or not self._retryable(exc):
                    raise self._wrap(exc, tried=len(tried)) from exc
                attempt += 1
                logger.warning("answer attempt %d failed (%s); retrying once", attempt, exc)

    def _failover(
        self, exc: BaseException, lease: Lease, *, tried: set[str], emitted: bool
    ) -> Lease | None:
        """Cool ``lease`` if it is at fault, and return the next key to try.

        ``None`` means "not a key problem, or nothing left to fail over to" and hands the
        decision back to the retry budget. The failure is always *recorded* either way, even
        when this ask has no attempt left to spend on it, so the next ask starts somewhere
        better than where this one ended.
        """
        if not isinstance(exc, AnswerError) or not is_key_fault(exc.code):
            return None
        cooled = self._keys.report_failure(
            lease,
            exc.code,
            retry_after=exc.retry_after,
            detail=str(exc),
            daily_limit=exc.daily_limit,
            day_window=exc.day_window,
        )
        if not cooled or emitted or len(tried) >= self._key_attempts:
            return None
        nxt = self._keys.acquire(exclude=frozenset(tried), model=self._model)
        if nxt is None:
            return None
        logger.info(
            "%s key %s failed (%s); failing over to %s",
            self._provider,
            lease.fingerprint,
            exc.code,
            nxt.fingerprint,
        )
        return nxt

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

    def _wrap(self, exc: BaseException, *, tried: int = 1) -> AnswerError:
        if isinstance(exc, AnswerError):
            if tried > 1 and is_key_fault(exc.code):
                # Say that rotation happened and still did not help. Without this the operator
                # reads "rate limited" and goes looking for the one key they know about.
                return AnswerError(
                    exc.code,
                    f"{exc} -- tried {tried} of {len(self._keys)} {self._provider} keys",
                    status=exc.status,
                    retry_after=exc.retry_after,
                    daily_limit=exc.daily_limit,
                    day_window=exc.day_window,
                )
            return exc
        if isinstance(exc, httpx.ReadTimeout):
            return AnswerError("answer_stalled", f"{self._provider} stopped sending mid-answer")
        if isinstance(exc, httpx.ConnectTimeout | httpx.ConnectError):
            return AnswerError("answer_timeout", f"could not reach {self._provider}")
        # Some transport errors (a dropped connection, a pool timeout) carry no message at all.
        why = str(exc) or type(exc).__name__
        return AnswerError("answer_upstream", f"{self._provider} request failed: {why}")

    def _error(self, response: httpx.Response) -> AnswerError:
        status = response.status_code
        detail = self._detail(response)
        logger.debug("answer provider returned %d: %.400s", status, response.text)
        if status in (401, 403):
            return AnswerError(
                "answer_auth",
                f"{self._provider} rejected the API key ({status})",
                status=status,
            )
        window, google_delay, daily_limit = (None, None, None)
        if status == 429:
            window, google_delay, daily_limit = google_quota(_json_or_none(response))
        if window == "day" or window == "none":
            # Gemini's own say-so, read off the quota it names rather than its wording.
            why = (
                "has used up its daily quota"
                if window == "day"
                else "has no free quota for this model (limit: 0)"
            )
            return AnswerError(
                "answer_quota",
                f"{self._provider} says this key {why} ({detail})",
                status=status,
                daily_limit=daily_limit,
            )
        if status == 402 or (status == 429 and window is None and _is_quota(detail)):
            # Out of credit rather than going too fast, which the key pool has to tell apart:
            # a rate limit lifts by itself in seconds, a spent account does not, and retrying
            # it on that cadence for the rest of the interview wastes a request per ask.
            # Matched off the provider's own wording, narrowly, the same way
            # `_drop_reasoning_effort` matches its 400.
            return AnswerError(
                "answer_quota",
                f"{self._provider} says this key is out of quota ({detail})",
                status=status,
            )
        if status == 429:
            retry_after = parse_retry_after(response.headers.get("Retry-After"))
            if retry_after is None:
                retry_after = google_delay
            suffix = f", retry in {retry_after:.0f}s" if retry_after is not None else ""
            day = _DAY_LIMIT.search(response.text)
            if day is not None:
                # A rolling daily cap: still a rate limit (it lifts by itself, at the time the
                # provider gives), but one the pool learns a daily figure from.
                unit = "tokens" if day.group(1).upper() == "TPD" else "requests"
                return AnswerError(
                    "answer_rate_limited",
                    f"{self._provider} says this key used up its {unit} per day{suffix}",
                    status=status,
                    retry_after=retry_after,
                    daily_limit=int(day.group(2)) if unit == "requests" else None,
                    day_window=True,
                )
            return AnswerError(
                "answer_rate_limited",
                f"{self._provider} rate limited the request{suffix}",
                status=status,
                retry_after=retry_after,
            )
        if status in (400, 403) and _is_region(detail):
            # Before the bad-request branch: it would say "check the model", and the model is
            # fine. Not a key fault either -- every key fails the same way from here.
            setting = self._model_setting.removesuffix("_model") + "_provider"
            return AnswerError(
                "answer_region",
                f"{self._provider} does not serve this server's location ({detail}); "
                f"no key or model will work from here, so set {setting} to another provider",
                status=status,
            )
        if status == 413:
            # Not a 5xx: re-sending the same request gets the same refusal, so it must not be
            # retried; the caller can only send less (see `too_large_numbers`).
            return AnswerError(
                "answer_too_large",
                f"{self._provider} says the request is too large for {self._model} ({detail})",
                status=status,
            )
        if status in (400, 404):
            return AnswerError(
                "answer_bad_request",
                f"{self._provider} rejected model {self._model!r}"
                f" -- check {self._model_setting} ({detail})",
                status=status,
            )
        return AnswerError(
            "answer_upstream", f"{self._provider} returned {status} ({detail})", status=status
        )

    @staticmethod
    def _detail(response: httpx.Response) -> str:
        payload = _json_or_none(response)
        if payload is None:
            return response.text[:200].strip() or "no detail"
        error = _error_object(payload)
        if error is not None:
            return str(error.get("message") or error)[:200]
        if isinstance(payload, dict) and payload.get("error"):
            return str(payload["error"])[:200]
        return str(payload)[:200]

    async def shutdown(self) -> None:
        if self._http is not None:
            await self._http.aclose()
            self._http = None


def build_key_pools(
    settings, *, previous: Mapping[str, KeyPool] | None = None
) -> dict[str, KeyPool]:
    """One pool per provider that has keys, to be shared by both answer stages.

    Built here rather than inside each factory because sharing is the point: two engines on the
    same provider must see one view of which keys are cooling. ``previous`` carries health
    across a configuration change -- a pool whose keys are unchanged is reused outright, and
    one whose keys changed inherits the health of every key that survived (see
    ``KeyPool.adopt``), so editing an unrelated setting cannot send the next ask back at a key
    that was rate limited a second ago.
    """
    pools: dict[str, KeyPool] = {}
    for provider in ANSWER_PROVIDER_NAMES:
        keys = settings.provider_api_keys(provider)
        if not keys:
            continue
        pool = KeyPool(
            provider,
            keys,
            rate_limit_cooldown_s=settings.answer_key_rate_limit_cooldown_s,
            auth_cooldown_s=settings.answer_key_auth_cooldown_s,
            quota_cooldown_s=settings.answer_key_quota_cooldown_s,
        )
        before = (previous or {}).get(provider)
        if before is not None and before.keys == keys and before.cooldowns == pool.cooldowns:
            # Nothing about this provider changed, so keep the live pool rather than a copy of
            # it: the cursor and every cooldown are state, not configuration.
            pools[provider] = before
            continue
        if before is not None:
            pool.adopt(before)
        pools[provider] = pool
    return pools


def build_answer_engine(
    settings,
    *,
    pools: Mapping[str, KeyPool] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> AnswerEngine | None:
    """The engine named by ``answer_provider``, or None when answers are unavailable.

    ``pools`` is the shared key-pool registry. Omitted, a private one is built from
    ``settings`` -- correct for a single engine, but then the two stages would each cool keys
    the other knows nothing about, so the server passes one registry to both.
    """
    return _build_engine(
        transport=transport,
        setting_prefix="answer",
        provider=settings.answer_provider,
        config=settings.answer_provider_config(),
        pools=pools if pools is not None else build_key_pools(settings),
        temperature=settings.answer_temperature,
        max_tokens=settings.answer_max_tokens,
        connect_timeout_s=settings.answer_connect_timeout_s,
        stall_timeout_s=settings.answer_stall_timeout_s,
        retries=settings.answer_retries,
        key_attempts=settings.answer_key_attempts,
        reasoning_effort=settings.answer_reasoning_effort,
    )


def build_quick_answer_engine(
    settings,
    *,
    pools: Mapping[str, KeyPool] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> AnswerEngine | None:
    """The pre-answer engine named by ``answer_quick_provider``, or None when it is off.

    A sibling rather than a flag on ``build_answer_engine``: the two stages read disjoint
    settings and name different variables in their errors, so a stage argument threaded
    through the factory would have to be unpacked again at every call site anyway.
    """
    return _build_engine(
        transport=transport,
        setting_prefix="answer_quick",
        provider=settings.answer_quick_provider,
        config=settings.answer_quick_provider_config(),
        pools=pools if pools is not None else build_key_pools(settings),
        temperature=settings.answer_quick_temperature,
        max_tokens=settings.answer_quick_max_tokens,
        connect_timeout_s=settings.answer_quick_connect_timeout_s,
        stall_timeout_s=settings.answer_quick_stall_timeout_s,
        retries=settings.answer_quick_retries,
        key_attempts=settings.answer_quick_key_attempts,
        reasoning_effort=settings.answer_quick_reasoning_effort,
    )


def build_fallback_answer_engine(
    settings,
    *,
    pools: Mapping[str, KeyPool] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> AnswerEngine | None:
    """The fallback answer engine named by ``answer_fallback_provider``, or None.

    None as well when it would call the same provider and model as the answer proper, which
    would just repeat the request that is already slow or failing. No retries: the fallback
    only runs once the answer proper has already cost the candidate seconds.
    """
    if settings.answer_fallback_provider == "off" or not settings.answer_fallback_is_distinct():
        return None
    return _build_engine(
        transport=transport,
        setting_prefix="answer_fallback",
        provider=settings.answer_fallback_provider,
        config=settings.answer_fallback_provider_config(),
        pools=pools if pools is not None else build_key_pools(settings),
        temperature=settings.answer_temperature,
        max_tokens=settings.answer_max_tokens,
        connect_timeout_s=settings.answer_connect_timeout_s,
        stall_timeout_s=settings.answer_stall_timeout_s,
        retries=0,
        key_attempts=settings.answer_key_attempts,
        reasoning_effort=settings.answer_fallback_reasoning_effort,
    )


def build_screen_answer_engine(
    settings,
    *,
    pools: Mapping[str, KeyPool] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> AnswerEngine | None:
    """The engine that writes the answer to a screen ask, or None to use the normal one.

    Same prompt and transcript as any answer proper; only the model and the token cap
    differ. None when it is off, or would be the same provider and model as the answer.
    """
    if settings.screen_answer_provider == "off" or not settings.screen_answer_is_distinct():
        return None
    return _build_engine(
        transport=transport,
        setting_prefix="screen_answer",
        provider=settings.screen_answer_provider,
        config=settings.screen_answer_provider_config(),
        pools=pools if pools is not None else build_key_pools(settings),
        temperature=settings.answer_temperature,
        max_tokens=settings.screen_answer_max_tokens,
        connect_timeout_s=settings.answer_connect_timeout_s,
        stall_timeout_s=settings.answer_stall_timeout_s,
        retries=settings.answer_retries,
        key_attempts=settings.answer_key_attempts,
        reasoning_effort=settings.screen_answer_reasoning_effort,
    )


def build_screen_engine(
    settings,
    *,
    pools: Mapping[str, KeyPool] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> OpenAICompatibleAnswerEngine | None:
    """The screen-analysis engine named by ``screen_provider``, or None when it is off.

    A third sibling of the two answer factories, sharing their key pools: a Gemini key that is
    rate limited for screen analysis is rate limited for an answer too. No retries -- the
    answer proper is waiting on this, and a second attempt would rarely beat the timeout.
    """
    engine = _build_engine(
        transport=transport,
        setting_prefix="screen",
        provider=settings.screen_provider,
        config=settings.screen_provider_config(),
        pools=pools if pools is not None else build_key_pools(settings),
        temperature=0.0,
        max_tokens=settings.screen_max_tokens,
        connect_timeout_s=3.0,
        stall_timeout_s=settings.screen_timeout_s,
        retries=0,
        key_attempts=settings.screen_key_attempts,
        reasoning_effort=settings.screen_reasoning_effort,
    )
    return engine


def _build_engine(
    *,
    setting_prefix: str,
    provider: str,
    config: tuple[str, tuple[str, ...], str],
    pools: Mapping[str, KeyPool],
    temperature: float,
    max_tokens: int | None,
    connect_timeout_s: float,
    stall_timeout_s: float,
    retries: int,
    key_attempts: int,
    reasoning_effort: str,
    #: Only a test passes this, the same way OpenAICompatibleAnswerEngine takes one: it is
    #: how a factory test can assert on the request a setting actually produces.
    transport: httpx.AsyncBaseTransport | None = None,
) -> OpenAICompatibleAnswerEngine | None:
    """Both stages' factory.

    Degrades rather than failing, like the caption engine: a server with no API key is still
    perfectly capable of transcribing, and should start -- and a server with no *pre-answer*
    key is still perfectly capable of answering.

    ``setting_prefix`` is what makes every message name the variable the operator actually has
    to edit, which is the whole reason this is parameterised rather than written twice.
    """
    if provider == "off":
        return None
    if provider not in ANSWER_PROVIDER_NAMES:
        raise ValueError(f"unknown {setting_prefix}_provider {provider!r}")

    base_url, api_keys, model = config
    pool = pools.get(provider)
    if not api_keys or pool is None:
        logger.warning(
            "no API key for %s_provider=%s -- that stage is off. Add one with "
            "POST /v1/config/llm/keys/%s (several keys are rotated over), or set "
            "%s_provider=off to silence this.",
            setting_prefix,
            provider,
            provider,
            setting_prefix,
        )
        return None

    return OpenAICompatibleAnswerEngine(
        keys=pool,
        base_url=base_url,
        model=model,
        provider=provider,
        temperature=temperature,
        max_tokens=max_tokens,
        connect_timeout_s=connect_timeout_s,
        stall_timeout_s=stall_timeout_s,
        retries=retries,
        key_attempts=key_attempts,
        reasoning_effort=reasoning_effort,
        model_setting=f"{setting_prefix}_MODEL",
        transport=transport,
    )
