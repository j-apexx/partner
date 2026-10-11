"""Answer generation: "what should I say?" -> streamed text.

The shape mirrors ``captions.py``: a Protocol, one implementation, and ``build_*`` factories
that degrade to ``None`` rather than failing, because answers are an enhancement and a
missing API key must not stop the server transcribing.

Two factories over that one implementation, because an ask is answered in one or two stages: a
small fast *pre-answer* the candidate can start speaking within a couple of seconds, and --
unless the pre-answer reports that it was the whole answer -- the answer proper behind it. The
difference between the two requests is entirely configuration, how much transcript they are
sent, and which output contract gets appended: see OUTPUT_CONTRACT, QUICK_OUTPUT_CONTRACT and
recent_transcript below.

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
from collections.abc import AsyncIterator, Iterable, Mapping
from dataclasses import dataclass
from typing import Protocol

import httpx

from keypool import KeyPool, Lease, is_key_fault, parse_retry_after
from transcript import OMISSION_MARKER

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


#: Framing for the user turn. Not instructional -- what to say lives in the client's prompt
#: and how to shape it lives in OUTPUT_CONTRACT below.
TRANSCRIPT_PREAMBLE = 'Interview transcript so far. "You" is me; "They" is the interviewer.\n\n'

ASK_SUFFIX = "\n\nWhat should I say?"

#: Appended to every system prompt, after the caller's own. The answer is read aloud off a
#: terminal, seconds after it appears and with somebody waiting, so its *shape* belongs to
#: the medium rather than to the caller: decoration like bold, tables and emoji is unreadable
#: out loud, and a client prompt must not be able to opt out of that. What role the candidate
#: is interviewing for stays the client's business -- see SYSTEM_PROMPT in client_cli.
#:
#: Layout, though, is read with the eye rather than spoken: paragraph breaks and dashed lines
#: are how the candidate finds their place in a 400-word answer while still talking. They are
#: asked for, not merely tolerated. Only the markup that has to be pronounced is banned.
#:
#: Depth lives here for the same reason, and not in the client prompt: a thin answer is as
#: useless out loud as a decorated one, and a prompt the client can rewrite at will cannot be
#: where the floor is set. Measured, a model left to its own judgement of "an interview
#: answer" settles at ~1100 characters and stops before the recommendation; asked plainly for
#: the full thing, the same model gives ~4600 and `finish_reason: stop`. So ask plainly.
#:
#: Deliberately no word count. A number anchors in both directions -- it lifts an answer the
#: model would have cut short, and caps the one that deserved twice as much. Naming what has
#: to be covered instead makes length a consequence of the question rather than a target.
#:
#: QUICK_OUTPUT_CONTRACT below inverts both of those decisions in its MORE mode, and does so
#: on purpose rather than by oversight: the medium is the same, the moment is not. This contract
#: is read by a candidate who has the floor; that one is read by a candidate who has two
#: seconds. Its COMPLETE mode is a third thing again -- a short answer that is nonetheless the
#: whole of it, for a turn where this contract would never have been worth running.
#:
#: "No explanation of your answer" used to sit in the formatting section, which read as "do
#: not reason" rather than the intended "do not add notes about the answer". Reasoning is the
#: substance now, so the two are kept apart and named.
OUTPUT_CONTRACT = """\
These rules override any conflicting instruction above.

Substance. Give the whole answer rather than a summary of it. Do not stop before you have
covered why the situation is the way it is, the options and what each one costs, the one I
should pick, and how I would know it worked -- and where the question deserves more than
that, keep going. Length follows from what the question needs: a genuinely simple question
gets a short answer, a hard one gets as much as it takes, and nothing gets compressed into
three sentences. Reasoning belongs inside the words I speak, not in notes about the answer
afterwards.

Form. Reply with only the words I should say, in the first person, as plain speakable
sentences. Nothing else: no preamble, no sign-off, no restating of the question, no commentary
on your own answer, no mention of the transcript or of being a model.

Lay it out so I can find my place while I am talking. Break it into short paragraphs, one
point each, with a blank line between them. Where the answer really is a list -- options,
steps, checks -- give me one item per line starting with a dash, each short enough to say in
a single breath.

No markdown decoration, though, because I have to pronounce what you write: no asterisks for
bold or italic, no backticks, no headings, no tables, no emoji or decorative symbols, no
square-bracket annotations.

Write what a person would actually say out loud."""


#: The pre-answer's two possible verdicts on whether the answer proper is needed, emitted as
#: its own first line and stripped before any text reaches the client. Constants rather than
#: literals because QUICK_OUTPUT_CONTRACT asks for exactly these words, and a parser that
#: drifts from the prompt is a parser that silently never fires again.
VERDICT_COMPLETE = "COMPLETE"
VERDICT_MORE = "MORE"

_VERDICTS = {VERDICT_COMPLETE.lower(): True, VERDICT_MORE.lower(): False}

#: How far into the stream to keep looking for the end of the first line. The longest verdict
#: is 8 characters; the rest is room for the punctuation and emphasis a model adds unbidden.
#: Past this with no newline in sight there is no verdict line to find -- the model is already
#: writing the bridge -- and holding bytes back any longer would cost this stage the one thing
#: it has.
_VERDICT_SCAN_CHARS = 16

#: Appended to every *pre-answer* system prompt, where OUTPUT_CONTRACT is appended to the full
#: one. This text exists to be spoken within two seconds of the question, while the real answer
#: is still being written, and it inverts two of the decisions above.
#:
#: It names a length where the contract above refuses to. A number anchors in both directions,
#: which is exactly what is wanted here and exactly what is not wanted there: this stage has a
#: hard deadline, so being anchored short is the point.
#:
#: And it asks for *less* than the model would volunteer, where the contract above asks for
#: more. A token cap cannot do that job: the provider cuts the stream wherever the budget runs
#: out, and mid-sentence is unreadable aloud (see answer_max_tokens in config.py).
#: answer_quick_max_tokens bounds spend; brevity has to come from the prompt.
#:
#: Two modes, because some interview turns need no fuller answer at all -- a greeting, a
#: courtesy, where the candidate is based. The first line is a *verdict* rather than advice:
#: it is parsed by take_quick_verdict below, never shown, and a COMPLETE ends the ask (see
#: Session._run_ask). Asked for as a prefix rather than a suffix so the answer proper can be
#: cancelled while it is still being written, and as a bare word rather than JSON because the
#: bridge is streamed to the screen character by character and a JSON wrapper would mean
#: buffering the whole object -- destroying the 0.26s first token this stage exists for.
#:
#: The bar for COMPLETE is deliberately high and the asymmetry is stated in the prompt itself,
#: because it is the whole argument: a wrongly-claimed COMPLETE is paid for in the interview,
#: with the candidate holding two sentences and nothing behind them, while a redundant MORE is
#: paid for in screen space. Hence "MORE is the default, and COMPLETE is the exception you have
#: to earn", and hence the server disbelieving the verdict unless the bridge finished cleanly
#: and actually said something.
#:
#: The hardest requirement is the negative one, and with two modes it is more load-bearing
#: rather than less. Whatever this says, the candidate has already said out loud by the time
#: the full answer appears, so a MORE must not commit them to anything that answer may
#: contradict -- and a COMPLETE must not open a subject that nothing is going to finish.
#:
#: The two cadences are part of that. A MORE has to *land unfinished*: the interviewer should
#: already expect more, because more is coming out of the candidate's mouth in a second. But
#: unfinished is not unsure -- hedging ("at a high level", "let me think about that") buys the
#: same signal at the price of sounding like someone who does not know, which in an interview
#: is the more expensive of the two. A COMPLETE lands finished, because it is.
#:
#: One known leak, deliberately not fixed: a model that writes the verdict and the text on the
#: *same* line gets no verdict (so the answer proper runs, which is the safe direction) but the
#: word itself reaches the screen. Stripping a bare leading MORE with no newline after it would
#: mangle a legitimate "More than anything, I care about latency." -- a worse trade.
QUICK_OUTPUT_CONTRACT = """\
These rules override any conflicting instruction above.

Answer in two parts: one verdict word alone on the first line, then the words I should say.
Nothing before the verdict word and nothing else on that line.

The verdict. COMPLETE means the sentences you are about to write are the whole answer and
nothing further is needed. MORE means they are only the opening of a longer one.

Write COMPLETE for small talk, and for questions whose honest answer is one fact about me: a
greeting, a pleasantry, a courtesy, how I am, where I am based, my notice period, when I could
start, whether I would relocate. Those are always COMPLETE -- answer them properly in a
sentence or two and there is genuinely nothing a longer answer would add that I would want said
out loud.

Write MORE for everything else, and when in doubt write MORE. Any question about how something
works, about how I would build or fix or decide something, or about my experience beyond a
single fact, is a MORE however simple it looks and however short an answer you could give it.
If you are weighing the two up at all, that is a MORE. Getting this wrong towards COMPLETE
leaves me standing in front of an interviewer with two sentences and nothing behind them;
getting it wrong towards MORE costs me a few lines of screen I can ignore.
So MORE is the default, and COMPLETE is for the handful of turns named above.

After MORE. Two or three sentences, no more: this is the opening of my answer, not my answer.
A fuller answer to the same question is being written right now and will appear underneath
yours in a few seconds, which I will read straight on from yours. Say what the question is
really about, and commit to the direction I am going to argue -- in a clause, with none of the
reasoning yet. Then stop and leave the detail to the answer that follows.

Do not try to be complete. No options, no trade-offs, no numbers, no worked recommendation,
no list of what you are about to cover, and no promise about what comes next -- the fuller
answer is not written yet and anything you announce here it may contradict, after I have
already said it out loud.

Land it unfinished. The last sentence has to open the next thought rather than close the
subject, because I am about to keep talking and the person listening should already expect
that. Nothing that sounds like a conclusion: no "so that is how I would approach it", no "in
short", no summary, no wrapping up.

Unfinished is not unsure, though. No hedging, no "at a high level", no "let me think about
that", no asking for a moment, no apologising. I am someone who has started answering and is
still going, not someone who does not know.

After COMPLETE. One to three sentences that are the whole of it, because nothing is coming
after them. Answer properly rather than briefly: warmly for a greeting or small talk, plainly
and specifically for a single fact. Land this one finished -- it should sound like a complete
thought, because it is one. Do not open a subject you are not going to finish.

Either way. Never say that you are being brief, never apologise for it, never mention that
another answer is coming, and never mention the verdict word or that you were asked for one.

If the question was cut off, or you genuinely cannot tell what is being asked, write MORE --
you cannot have finished answering a question you could not read -- and then give me only the
one sentence that buys time: that I want to make sure I have the question right.

Form. After the verdict line, reply with only the words I should say, in the first person, as
plain speakable sentences. Nothing else: no preamble, no sign-off, no restating of the
question, no commentary on your own answer, no mention of the transcript or of being a model.

No markdown decoration, because I have to pronounce what you write: no asterisks for bold or
italic, no backticks, no headings, no tables, no bullet points, no emoji or decorative
symbols, no square-bracket annotations. One paragraph after the verdict line, no blank lines.

Write what a person would actually say out loud in the first two seconds of answering."""


def compose_system_prompt(role_prompt: str) -> str:
    """The caller's role prompt, then the output contract.

    The contract goes last on purpose: the closing instruction is the one a model weights
    most heavily, so a client prompt that asks for bullet points loses to it rather than
    fighting it.
    """
    return f"{role_prompt.strip()}\n\n{OUTPUT_CONTRACT}"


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
    keeps the part that matters. ``max_chars`` of 0 or less means no trim.
    """
    if max_chars <= 0 or len(transcript) <= max_chars:
        # Byte-identical, and in particular unmarked: a transcript that fits was not trimmed,
        # whatever the client may already have done to it before sending it.
        return transcript

    lines = transcript.split("\n")
    kept: list[str] = []
    budget = max_chars - len(TRANSCRIPT_OMITTED_MARKER) - 1
    for line in reversed(lines):
        if line == TRANSCRIPT_OMITTED_MARKER:
            # The client's own marker. Dropped here and re-added below, so there is never more
            # than one and it never ends up in the middle.
            continue
        cost = len(line) + 1
        if kept and cost > budget:
            break
        if not kept and cost > budget:
            # One turn longer than the whole budget -- consecutive turns get merged into a
            # single paragraph, so this is reachable. Keep its tail: that is where the question
            # is, and half a question beats none.
            kept.append(line[-budget:] if budget > 0 else "")
            break
        budget -= cost
        kept.append(line)
    return "\n".join([TRANSCRIPT_OMITTED_MARKER, *reversed(kept)])


def compose_quick_system_prompt(role_prompt: str) -> str:
    """The caller's role prompt, then the pre-answer contract.

    Same shape and same ordering argument as ``compose_system_prompt``, over the same client
    role prompt. Only the contract differs, which is the point: *who* the candidate is does
    not change between the two stages, and only the server knows one of them has two seconds
    to live.
    """
    return f"{role_prompt.strip()}\n\n{QUICK_OUTPUT_CONTRACT}"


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
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status = status
        self.retry_after = retry_after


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

    def _body(self, system_prompt: str, transcript: str) -> dict:
        body = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": TRANSCRIPT_PREAMBLE + transcript + ASK_SUFFIX},
            ],
            "stream": True,
            "temperature": self._temperature,
            "top_p": 1,
        }
        # Only when configured. Omitted, the provider applies the model's own output ceiling,
        # which beats any number we could guess here: a cap is shared with hidden reasoning, so
        # a snug one truncates mid-sentence or eats the whole answer. (`max_tokens` is the
        # deprecated spelling in this dialect; newer endpoints reject it.)
        if self._max_tokens:
            body["max_completion_tokens"] = self._max_tokens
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

    async def stream(
        self, *, system_prompt: str, transcript: str, outcome: dict | None = None
    ) -> AsyncIterator[str]:
        body = self._body(system_prompt, transcript)
        client = await self._client()

        emitted = False
        attempt = 0
        #: Keys already spent on this ask, so a failover never hands back the one that just
        #: failed, and so the error we give up with can say how many were tried.
        tried: set[str] = set()
        lease = self._keys.acquire()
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
            lease, exc.code, retry_after=exc.retry_after, detail=str(exc)
        )
        if not cooled or emitted or len(tried) >= self._key_attempts:
            return None
        nxt = self._keys.acquire(exclude=frozenset(tried))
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
                )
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
            return AnswerError(
                "answer_auth",
                f"{self._provider} rejected the API key ({status})",
                status=status,
            )
        if status == 402 or (status == 429 and _is_quota(detail)):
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
            suffix = f", retry in {retry_after:.0f}s" if retry_after is not None else ""
            return AnswerError(
                "answer_rate_limited",
                f"{self._provider} rate limited the request{suffix}",
                status=status,
                retry_after=retry_after,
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
) -> AnswerEngine | None:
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
