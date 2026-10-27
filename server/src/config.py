"""Server configuration, in two halves that come from two different places.

:class:`Settings` is the environment: every field is settable via an ``MS_``-prefixed
environment variable (and a ``.env`` file). Transcription, captions, segmentation, echo, the
HTTP bind and the store URLs -- everything that is a property of *this machine*, decided before
the process starts and unchanged while it runs.

:class:`LlmSettings` is the database: the answer settings and the provider keys, stored in
Postgres and changed through the admin API without a restart. No ``MS_`` variable sets any of
them, which is the point -- see that class.

So ``MS_DATABASE_URL`` is the hinge. Without it there is no stored configuration, and
therefore no API keys and no answers; transcription is unaffected, and entirely local as ever.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from contracts import (
    ANSWER_BRIEF,
    OUTPUT_CONTRACT,
    QUICK_OUTPUT_CONTRACT,
    SCREEN_ANSWER_OUTPUT_CONTRACT,
    SCREEN_PROMPT,
)

#: (base_url, default_model) per answer provider. All three speak the OpenAI chat-completions
#: dialect, so one engine drives them and the choice is a config string.
ANSWER_PROVIDERS: dict[str, tuple[str, str]] = {
    "groq": ("https://api.groq.com/openai/v1", "openai/gpt-oss-120b"),
    "openrouter": ("https://openrouter.ai/api/v1", "meta-llama/llama-3.3-70b-instruct"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-2.0-flash"),
}

#: Default model for the *pre-answer* stage, where ANSWER_PROVIDERS holds the default for the
#: answer proper. Listed only where the two differ: that stage wants the smallest model that
#: writes a plausible sentence fast, not the best one, and groq's default above is the 120b.
#: Measured on groq, two or three sentences of bridge: gpt-oss-20b at `low` reasoning effort
#: answers in 0.26s end to end. The other two providers' defaults are already small enough to
#: be reasonable here. Nothing in the stage depends on the model being this one -- it is the
#: fastest thing that writes a usable sentence, and the next account over may have a faster.
ANSWER_QUICK_DEFAULT_MODELS: dict[str, str] = {
    "groq": "openai/gpt-oss-20b",
}

#: Default model for the *answer proper*, where it differs from ANSWER_PROVIDERS. Gemini's
#: listed default is an old model kept for other uses; the answer runs on Flash-Lite at `low`
#: effort, with Groq's gpt-oss-120b as its fallback (see `answer_fallback_*`).
ANSWER_DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-3.5-flash-lite",
}

#: Default model for the *fallback answer*. It only runs when the answer is already late, so
#: it is the fast provider's strongest model.
ANSWER_FALLBACK_DEFAULT_MODELS: dict[str, str] = {
    "groq": "openai/gpt-oss-120b",
}

#: Default model for an answer *from the screen* (the client's screen-ask key): code and
#: problems on screen want the stronger reasoner, and it is fast on Groq.
SCREEN_ANSWER_DEFAULT_MODELS: dict[str, str] = {
    "groq": "openai/gpt-oss-120b",
}

#: Default model for *screen analysis*, per provider. Every entry has to read images, which
#: none of the answer defaults above need to.
#:
#: Gemini's was measured on a 1920x1080 screenshot of a problem statement and code, against
#: every Flash model one account listed: gemini-3.5-flash copied all of it exactly in 1.8s.
#: gemini-3.8-flash and gemini-3.7-flash were listed but never answered at all -- not even a
#: text-only "Say hi" -- 3.6-flash dropped parts of the code, and gemini-flash-latest took 10s.
#: A listed model is not a working one: a model that hangs shows up as `timeout` on the screen
#: stage, and `screen_model` on the settings page overrides this without a deployment.
#: Default model for the *Interview Coach* (see ``coach/``), per provider. The coach grades
#: answers and rewrites prompts, which wants the strongest reasoner a provider has rather than
#: the fastest: nothing it does is waited on by a candidate mid-sentence.
COACH_DEFAULT_MODELS: dict[str, str] = {
    # Flash, not Pro: Pro models have no free-tier quota, and the coach runs on the same keys
    # as the answers, which are free-tier keys more often than not.
    "gemini": "gemini-3.5-flash",
    "groq": "openai/gpt-oss-120b",
    "openrouter": "google/gemini-2.5-pro",
}

#: The model the coach falls back to when its own has used up today's quota on every key. On
#: Gemini, quota is counted per model, so Flash-Lite still has its whole day when Flash is
#: spent. It is also what live answers run on (`ANSWER_DEFAULT_MODELS`), which is why the coach
#: only takes a share of it: see `coach_fallback_share`.
COACH_FALLBACK_DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-3.5-flash-lite",
}

SCREEN_DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-3.5-flash",
    "groq": "meta-llama/llama-4-scout-17b-16e-instruct",
    "openrouter": "google/gemini-2.5-flash",
}


def blank_means_unset(value: object) -> object:
    """``""`` -> ``None``, for the fields where an empty string has to mean "not set".

    A module function rather than only a validator because the config API reuses it (see
    ``llm_config.py``): blanking a token cap through the API has to mean exactly what blanking
    it in a ``.env`` means, and two copies of this rule would eventually disagree.
    """
    if isinstance(value, str) and not value.strip():
        return None
    return value


def split_keys(value: object) -> object:
    """One or many API keys from one string, however it was written.

    ``"a,b c"`` is two keys; a single key with no separator in it is one key. A JSON array is
    accepted too. None of those shapes is what the API writes -- it stores a list -- but a row
    edited by hand is the case this forgives, and forgiving it costs three lines.

    Blanks are dropped and duplicates collapsed, in order: the same key twice would look like
    two healthy keys that mysteriously share one rate limit.
    """
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        if text.startswith("["):
            try:
                value = json.loads(text)
            except ValueError:
                value = text.replace(",", " ").split()
        else:
            value = text.replace(",", " ").split()
    if not isinstance(value, list | tuple):
        return value
    seen: dict[str, None] = {}
    for item in value:
        if isinstance(item, str) and item.strip():
            seen.setdefault(item.strip())
    return list(seen)


class LlmSettings(BaseModel):
    """How this server answers -- and the one part of its configuration the environment does
    not supply.

    These live in Postgres (table ``llm_config``, see ``store/models.py``) and are changed
    through the admin API, taking effect on the next ask with no restart. The reason they are
    not ``Settings`` fields is exactly that: a field here is *not* settable with an ``MS_``
    variable, and a class that read some of its values from the environment and some from a
    database would be a class nobody could reason about. ``Settings`` is the environment;
    this is the database.

    The defaults below are therefore what a server with no stored configuration runs on -- and
    since the keys are part of this, a server with no database has no keys and so no answers.
    That is the trade this split makes: one source of truth for the answer path, at the cost of
    needing Postgres to use it. Transcription is unaffected and still entirely local.

    Frozen, like ``Settings``: a configuration change replaces this object (see ``runtime.py``)
    rather than mutating one an in-flight ask is reading.
    """

    model_config = ConfigDict(frozen=True)

    # ------------------------------------------------------------------ answers
    # "What should I say?": the client sends its own prompt and its own transcript, and the
    # server streams back an answer. The server keeps no conversation state, so this section
    # is only about which provider to call and how patient to be with it.
    answer_provider: Literal["groq", "openrouter", "gemini", "off"] = "gemini"
    #: Empty means ANSWER_DEFAULT_MODELS, then the provider's default from ANSWER_PROVIDERS.
    #: Hosted model ids are retired on short notice; a dead one comes back 404, which is why
    #: that error names this setting.
    answer_model: str = ""
    #: Overrides the provider's base URL. For an OpenAI-compatible proxy or a local stand-in
    #: during testing, which is otherwise impossible to point this at.
    answer_base_url: str = ""
    #: What every answer is for, sent first to both stages, before the client's notes for
    #: this interview. The default is ANSWER_BRIEF in contracts.py. Blank means no brief, and
    #: then the client's notes (and the contract) are the whole system prompt.
    answer_brief: str = Field(default=ANSWER_BRIEF, json_schema_extra={"multiline": True})
    #: *How* to answer: appended after the client's role prompt, which says what to answer
    #: (see compose_system_prompt in answers.py). The default is OUTPUT_CONTRACT in
    #: contracts.py, where the reasoning behind every line of it lives -- read that before
    #: editing this, because most of the text is load-bearing and some of it is the opposite
    #: of what it looks like.
    #:
    #: A setting rather than a constant because it is prose: it wants rereading between
    #: interviews, it is the first thing to try when answers come back the wrong shape, and
    #: until it moved here changing a word of it meant a deployment. Not frozen into the engine
    #: either -- it is composed per ask, so an edit applies to the very next keypress.
    #:
    #: Blank means append nothing, leaving the client's prompt as the whole system prompt.
    answer_output_contract: str = Field(
        default=OUTPUT_CONTRACT, json_schema_extra={"multiline": True}
    )
    #: Low but not zero: a steady answer rather than one rigid phrasing.
    answer_temperature: float = 0.3
    #: Unset, and then `max_completion_tokens` is left out of the request entirely and each
    #: provider applies the model's own output ceiling -- orders of magnitude above any answer
    #: we want, so `finish_reason: length` stops being a failure mode at all.
    #:
    #: A value here is a ceiling, not a target: the provider cuts the stream mid-sentence when
    #: it is hit, and hidden reasoning spends from the same budget, which is what made a snug
    #: cap fail unpredictably -- measured against gemini-3.1-flash-lite at `low` effort, a
    #: normal ask spends ~200 tokens on visible text and a wordy one ~390, and an ask where the
    #: model chose to deliberate got 16 tokens into the answer before `finish_reason: length`.
    #: So set it only to bound spend per ask. Answer length belongs to the prompt (see
    #: `answer_output_contract` above), and how long the model may think to
    #: `answer_stall_timeout_s` below. `answer_quick_max_tokens` *is* set, which is not the
    #: same decision made differently: there the cap bounds a stage that must not outlive its
    #: two seconds, and truncation is survivable because the full answer follows it.
    answer_max_tokens: int | None = None
    #: Reasoning models think inside the same token budget as the answer, and with a detailed
    #: system prompt they will happily spend all of it: measured, gpt-oss-120b burned 1753
    #: characters of hidden reasoning and emitted *zero* answer tokens before hitting the cap.
    #: "low" keeps that to a few characters. Blank it for a model that rejects the parameter
    #: (`allam-2-7b` returns 400); the engine also drops it and retries once if that happens.
    answer_reasoning_effort: str = "low"
    answer_connect_timeout_s: float = 5.0
    #: httpx's `read` timeout is per-read on a streaming response, so this doubles as the
    #: stall detector -- no separate watchdog task needed.
    #:
    #: Hidden reasoning is silence on the wire -- the provider sends nothing at all while the
    #: model thinks -- so this is really "how long the model may think before saying anything",
    #: and with `answer_max_tokens` unset it is the *only* bound on that. Measured generation
    #: is ~350 tokens/s, so 25s covers ~8700 tokens of deliberation; at 10s a thinking-heavy
    #: ask came back as an `answer_stalled` error instead of an answer.
    answer_stall_timeout_s: float = 25.0
    #: Wall clock for one whole answer, enforced with asyncio.timeout.
    #:
    #: A full answer is ~4600 characters (see `answer_output_contract` above), which streams in
    #: well under a minute even from a provider running at half the measured rate. So 120s is a
    #: backstop against a wedged request, not a patience budget -- deltas stream, so the
    #: candidate is reading text the whole time, and a stream that truly dies goes through the
    #: stall timeout above long before this.
    answer_total_timeout_s: float = 120.0
    #: One retry, and only before any token has been emitted. A silent retry mid-answer is
    #: worse than a visible failure.
    answer_retries: int = 1
    #: Sanity bound on an ask: the prompt and transcript come from the client, not from us.
    answer_max_request_chars: int = 32000
    #: Coalesce window for outbound deltas. The provider emits a chunk per token; one
    #: WebSocket frame each would swamp the outbound queue, whose overflow policy is to drop.
    #: 50ms against a 0.5s target is imperceptible and cuts the message count ~10x.
    answer_delta_flush_ms: int = 50

    # The fallback answer. A second provider the answer proper switches to when its own does
    # not start in time, fails before saying anything, or ends having said nothing. Measured on
    # a real interview: gemini-3.5-flash-lite at `medium` effort took 24-29s to its first token
    # on every ask, then returned 5xx on three asks in a row, while groq's gpt-oss-20b answered
    # the same prompts in ~1.1s. One slow provider must not cost the candidate the answer.
    #
    # The fallback never interrupts an answer that has started: once either stream has shown
    # text, it is the answer. It shares the answer proper's temperature, token cap, timeouts
    # and key attempts, and never retries -- by the time it runs there is no time for one.
    #: `off` turns the fallback off. Also off, in effect, when it would be the same provider
    #: and model as the answer proper, or when this provider has no key.
    answer_fallback_provider: Literal["groq", "openrouter", "gemini", "off"] = "groq"
    #: Empty means ANSWER_FALLBACK_DEFAULT_MODELS, then the provider's default.
    answer_fallback_model: str = ""
    answer_fallback_base_url: str = ""
    #: The fallback exists to be fast, so it should not deliberate.
    answer_fallback_reasoning_effort: str = "low"
    #: How long the answer proper may go without a first token before the fallback is started
    #: alongside it. Counted from when the answer's request goes out (after any screen
    #: reading). Whichever of the two speaks first is shown, and the other is cancelled.
    answer_fallback_after_s: float = Field(default=6.0, ge=0.5)
    #: The most the fallback's request may be, system prompt included, in characters; the
    #: transcript is trimmed (oldest turns first) to fit. 0 means the answer proper's size.
    #: The default fallback, Groq's gpt-oss-120b, refuses outright any request over its
    #: free tier's 8,000 tokens a minute -- and a profile, contract and brief alone can be
    #: 25,000 characters. 30,000 characters is about 6,500 tokens of English, leaving the
    #: answer room. When a provider still refuses one as too large and says by how much, the
    #: session trims to fit, retries once, and keeps to that size from then on.
    answer_fallback_max_request_chars: int = Field(default=30000, ge=0)

    # The pre-answer ("quick") stage. The candidate has to start speaking within about two
    # seconds of the question and a good answer takes about five, so each ask fires a second,
    # much smaller request in parallel whose two or three sentences are a bridge to read aloud
    # while the answer proper streams in underneath. Everything below is about making *one*
    # request fast rather than good: the settings mirror the ones above with far less patience.
    #
    # Nothing here can delay or *fail* the answer itself, but `answer_quick_can_finish` lets
    # this stage deliberately **replace** it -- some turns need no fuller answer at all, and on
    # those the bridge ends the ask on its own (see Session._run_ask).
    #
    # The settings are named answer_quick_*, so they sort with their siblings above; the
    # Python names around them read adjective-first (`quick_answer_engine`), because
    # `answer_quick_engine` reads as a verb phrase.
    #: `off` disables the stage and restores exactly the single-answer behaviour. Groq by
    #: default because it reaches a first token fastest, which is the only latency that matters
    #: here. Both stages may name the same provider: they get separate connection pools, so the
    #: small request never queues behind the large one.
    answer_quick_provider: Literal["groq", "openrouter", "gemini", "off"] = "groq"
    #: Empty means ANSWER_QUICK_DEFAULT_MODELS above, then the provider's own default. Unlike
    #: the primary, the right model here is the smallest fast one rather than the best one.
    answer_quick_model: str = ""
    answer_quick_base_url: str = ""
    #: The bridge's contract, the sibling of `answer_output_contract` above and the same kind
    #: of setting. The default is QUICK_OUTPUT_CONTRACT in contracts.py, which inverts two of
    #: the other contract's decisions on purpose -- it names a length, and it asks for less
    #: than the model would volunteer.
    #:
    #: One line of it is read by the server as well as by the model: the verdict word on the
    #: first line, which is what lets this stage end an ask (see `answer_quick_can_finish` and
    #: take_quick_verdict in answers.py). An edit that stops asking for COMPLETE or MORE does
    #: not break anything -- there is simply never a verdict, so the answer proper always runs.
    #:
    #: Blank means append nothing, which for this stage leaves the model with no instruction to
    #: be brief at all; `answer_quick_max_tokens` then truncates it mid-sentence instead.
    answer_quick_output_contract: str = Field(
        default=QUICK_OUTPUT_CONTRACT, json_schema_extra={"multiline": True}
    )
    answer_quick_temperature: float = 0.3
    #: A real cap, where `answer_max_tokens` is deliberately unset. Measured, a bridge is
    #: ~300 characters of visible text -- about 75 tokens -- plus whatever the model thinks
    #: first, so this is comfortable headroom rather than a target: the prompt (see
    #: `answer_quick_output_contract` above) is what keeps the bridge short, and this only
    #: bounds a model that decides to write an essay inside our two seconds.
    #:
    #: Truncation here is survivable in a way it is not for the primary, and now guaranteed to
    #: be: a bridge cut off at this cap can never end an ask, however complete it claimed to be
    #: (see Session._bridge_was_enough), so the answer proper always follows it.
    answer_quick_max_tokens: int | None = 384
    #: "low", matching the default model above, which is a reasoning one. Measured on
    #: gpt-oss-20b: at `low` the bridge came back in 0.26s, 298 characters, `finish: stop`;
    #: with this blank the same model spent its budget thinking instead and hit the cap
    #: mid-sentence, which is unreadable aloud and the one outcome this stage cannot afford.
    #:
    #: Blank it when pointing the stage at a model that rejects the parameter (`allam-2-7b`
    #: returns 400). Worth doing explicitly rather than leaving to the engine's shed-and-retry:
    #: that happens before the retry budget is consulted and the body is rebuilt per call, so
    #: it would spend a whole extra round trip on every single ask.
    answer_quick_reasoning_effort: str = "low"
    answer_quick_connect_timeout_s: float = 2.0
    #: Per-read, so also the stall detector. A bridge that goes quiet mid-sentence has missed
    #: its moment: fail fast and let the answer through rather than waiting it out.
    answer_quick_stall_timeout_s: float = 2.5
    #: Hard deadline for the stage, and therefore a *display* deadline too -- the answer's
    #: deltas are held behind this stage, so this is the longest the candidate can be kept
    #: waiting for text the server already has. It is also how long the server may take to
    #: learn whether the answer proper is wanted at all, since that verdict arrives on the
    #: bridge's first line. Measured, a first token from a small Groq model lands in 0.3-0.6s
    #: on a warm pool, so 3s is ample, and the hold only ever bites when the answer beats the
    #: bridge to its first token, which a 5s answer does not.
    answer_quick_total_timeout_s: float = 3.0
    #: None. A retry costs a whole round trip, after which the bridge would arrive later than
    #: the answer it was bridging to -- worse than no bridge at all.
    answer_quick_retries: int = 0
    #: How much of the transcript this stage is sent, from the end. 0 sends all of it.
    #:
    #: The bridge is answering the *last* question, so it needs that question and the shape of
    #: the exchange around it and nothing more, while the answer proper reasons over the
    #: interview and keeps the lot (see recent_transcript in answers.py). ~1000 tokens. A
    #: latency setting first -- every character here is paid for in time to first token, out
    #: of a two-second budget -- and a safety one second, since it also makes the stage usable
    #: against a small-context model.
    #:
    #: It was 2000, and on a real session that was too short: the interviewer's question sat a
    #: few sentences before their latest remarks, consecutive sentences by one speaker are one
    #: paragraph here, and 2000 characters from the end of a 5000-character paragraph held no
    #: question at all -- the bridge asked "Could you clarify what you're asking about?" while
    #: the answer proper, with everything, answered it. Prompt tokens are read far faster than
    #: answer tokens are written, so doubling this costs little time to first token; check
    #: `answer_stages.first_token_at` after changing it.
    answer_quick_context_chars: int = 4000
    #: Whether a `COMPLETE` verdict from the pre-answer may *cancel* the answer proper.
    #:
    #: Some turns need no fuller answer -- "hi, how are you", "where are you based", "what is
    #: your notice period". Measured, the answer proper is ~2300 characters arriving over 2.3s
    #: against the bridge's ~360 over 0.4s, so on those turns the candidate reads two good
    #: sentences and then has to visually skip an essay while talking. Honouring the verdict
    #: costs nothing when it is right: the answer's deltas are held behind the bridge anyway,
    #: so the stage that gets dropped was never on screen.
    #:
    #: The verdict is asked for either way -- one contract rather than two, so the bridge a
    #: candidate reads is the same text whatever this is set to, and this only governs whether
    #: it is honoured.
    #:
    #: The failure is asymmetric, and everything around it is built on that. A hard question
    #: wrongly called `COMPLETE` leaves the candidate with two sentences and nothing behind
    #: them, mid-interview; a redundant full answer costs some screen. Hence the high bar in
    #: `answer_quick_output_contract`, a verdict ignored unless the bridge finished cleanly and
    #: said something (Session._bridge_was_enough), and this as the valve for a model that
    #: over-claims regardless.
    answer_quick_can_finish: bool = True

    # ------------------------------------------------------------------ screen analysis
    # Every ask from the desktop client comes with a screenshot. A vision model reads it into
    # text -- the problem statement, code, errors, a slide -- and the answer proper is written
    # from that text and the transcript together. The pre-answer never sees it and never waits
    # for it: only the answer proper does, and its text is held behind the pre-answer anyway,
    # so the wait mostly costs nothing the candidate can see (see Session._analyse_screen).
    #
    # Two steps rather than an image sent to the answer model, because the answer models that
    # reason best do not read images. Anything going wrong here -- no key, a slow model, a
    # rejected image -- costs the screen text and nothing else: the answer goes ahead from the
    # transcript alone.
    #: `off` stops the client sending screenshots at all (it is told so in `ready`).
    screen_provider: Literal["groq", "openrouter", "gemini", "off"] = "gemini"
    #: Empty means SCREEN_DEFAULT_MODELS above. Must be a model that accepts images.
    screen_model: str = ""
    screen_base_url: str = ""
    #: What the vision model is told to copy off the screen. Default: SCREEN_PROMPT in
    #: contracts.py. A reply of exactly NOTHING adds nothing to the answer's prompt.
    screen_prompt: str = Field(default=SCREEN_PROMPT, json_schema_extra={"multiline": True})
    #: How long the answer proper waits for the screenshot to arrive after the ask. The client
    #: sends the ask first and the screenshot a moment later, so the pre-answer never waits for
    #: the capture or the upload.
    screen_wait_s: float = 3.0
    #: The limit on the analysis itself, once the screenshot is in.
    screen_timeout_s: float = 8.0
    #: A cap, because the output is read by the next model rather than a person and a page of
    #: code is the most it should ever need. Shared with hidden reasoning on a thinking model.
    screen_max_tokens: int | None = 2048
    #: "low" keeps a thinking model like Flash from spending seconds before it starts copying.
    #: Blank it for a model that rejects the parameter.
    screen_reasoning_effort: str = "low"
    #: Characters of the latest transcript the vision model is also given, from the end, whole
    #: turns at a time -- only to point it at the part of a busy screen the question is about.
    #: 0 sends the screenshot alone. ~600 covers the last couple of turns.
    screen_context_chars: int = 0
    #: When `screen_context_chars` is 0: the interviewer's latest lines sent with the screenshot
    #: instead, up to this many characters, so the vision model knows what they are asking
    #: about. Only their lines, newest first. 0 sends none.
    screen_interviewer_chars: int = 600
    screen_key_attempts: int = 2
    #: Also keep each reading in the transcript, at the point in the conversation it was taken,
    #: so later answers -- both stages -- can see what was on screen earlier. Needs the live
    #: transcript store (Redis); readings that say nearly the same as the last one are kept once.
    screen_in_transcript: bool = True

    # The answer to a *screen ask*: the client's second key, which sends a screenshot with the
    # ask. The same brief, notes, transcript and screen reading as any answer proper, but its
    # own rules (`screen_answer_output_contract`, adapted from the pre-answer's), written by a
    # different model under a token cap. The normal answer engine becomes its fallback. Asks
    # without a screenshot never use it.
    #: `off` writes screen asks with the normal answer engine, still under the rules below.
    screen_answer_provider: Literal["groq", "openrouter", "gemini", "off"] = "groq"
    #: Empty means SCREEN_ANSWER_DEFAULT_MODELS, then the provider's default.
    screen_answer_model: str = ""
    screen_answer_base_url: str = ""
    #: A ceiling, shared with hidden reasoning, hence `low` effort below: roughly 4000
    #: characters, which holds a short explanation and a complete solution.
    screen_answer_max_tokens: int | None = 1000
    screen_answer_reasoning_effort: str = "low"
    #: Appended in place of `answer_output_contract` for every screen ask, whichever engine
    #: writes it. The default is SCREEN_ANSWER_OUTPUT_CONTRACT in contracts.py: four to six
    #: spoken sentences, with a code block when code is asked for. Read per ask, like the other
    #: contracts, so an edit applies to the next keypress.
    screen_answer_output_contract: str = Field(
        default=SCREEN_ANSWER_OUTPUT_CONTRACT, json_schema_extra={"multiline": True}
    )

    # --- key rotation ----------------------------------------------------------------
    # Each provider takes *several* keys (below), and one ask may try more than one of them.
    # See keypool.py for the mechanism; these are its bounds.
    #: Distinct keys one ask may try before it gives up, per stage. A key-specific failure
    #: (429, 401, quota) costs a round trip to discover, which is why the pre-answer gets
    #: fewer: a 429 comes back in well under 100ms, so one failover fits inside its
    #: `answer_quick_total_timeout_s` and two do not. 1 disables failover without disabling
    #: rotation -- each ask still starts on a different key.
    answer_key_attempts: int = 3
    answer_quick_key_attempts: int = 2
    #: How long a key sits out after each class of failure. Pool-wide rather than per-stage: a
    #: key that is rate limited is rate limited for whoever asks next.
    #:
    #: A 429's own `Retry-After` wins over the first of these when the provider sends one.
    #: Rejected (401/403) and exhausted (402/quota) both need a human, so they sit out for
    #: long enough that a wrong key does not cost a request per ask, and short enough that
    #: fixing the billing does not need a restart -- and `DELETE .../cooldown` cuts it short.
    answer_key_rate_limit_cooldown_s: float = 20.0
    answer_key_auth_cooldown_s: float = 300.0
    answer_key_quota_cooldown_s: float = 900.0

    # One provider may hold several keys, which is what the rotation above is for: a free-tier
    # key has a per-key rate limit, and the engine cannot retry a 429 on the key that just hit
    # it.
    #
    # Write-only over the API and addressed by fingerprint, never read back -- see
    # `routes/config.py`. A list, but `split_keys` below also accepts "a,b" or a JSON array, so
    # a row written by hand parses the way an operator would expect.
    groq_api_keys: list[str] = Field(default_factory=list)
    openrouter_api_keys: list[str] = Field(default_factory=list)
    gemini_api_keys: list[str] = Field(default_factory=list)

    #: Characters of transcript the answer proper is sent, from the end, whole turns at a time.
    #: The client's own cap was ASK_CONTEXT_CHARS = 12000 and this replaces it, so the prompt
    #: is the size it has always been. 0 does *not* mean unlimited here: `recent_transcript`
    #: treats <= 0 as "no trim", and a server-owned transcript has no other bound -- unlike the
    #: client's, which `answer_max_request_chars` policed on the way in. The resolved text is
    #: clamped to that limit regardless, as a backstop.
    ask_context_chars: int = 12000

    # ------------------------------------------------------------------ interview coach
    # The Max plan's Interview Coach (``coach/``): grades a real interview, replays it through
    # the answer stages above, and tunes the user's prompt set. Its own model calls -- the
    # analysis, the grading, the rewriting -- go to this provider, on the same keys and the
    # same rotation as the answers; the replays go through the answer stages as configured.
    coach_provider: Literal["gemini", "groq", "openrouter"] = "gemini"
    #: Empty means COACH_DEFAULT_MODELS for the provider.
    coach_model: str = ""
    #: Sent as `reasoning_effort`. Grading and rewriting prompts is where thinking pays.
    coach_reasoning_effort: str = "high"
    #: Patience for one of the coach's own requests, whole. A graded exchange or a rewritten
    #: prompt pair is a long answer from a thinking model.
    coach_timeout_s: float = 240.0
    #: Rewrite-and-verify rounds before a run settles for "no verified improvement".
    coach_max_rounds: int = Field(default=3, ge=1, le=6)
    #: Runs one account may start per 24 hours. 0 means no limit.
    coach_daily_runs: int = Field(default=5, ge=0)
    #: Runs that may work at once, server-wide; the rest queue. They share the event loop
    #: with live sessions, so this stays small.
    coach_max_concurrent: int = Field(default=2, ge=1, le=10)
    #: Questions one run grades or judges at once.
    coach_concurrency: int = Field(default=3, ge=1, le=8)
    #: Questions one run replays at once. One, like a live interview: the pre-answer's model
    #: is tuned for a single ask (a 3s budget on a free tier), and replays racing each other
    #: for its keys come back without one.
    coach_replay_concurrency: int = Field(default=1, ge=1, le=8)
    #: The model the coach falls back to once `coach_model` has used up today's quota on every
    #: key, and leaves again when it is back. Empty means COACH_FALLBACK_DEFAULT_MODELS for the
    #: provider; "off" means no fallback (the run stops, to be resumed).
    coach_fallback_model: str = ""
    #: How far into each key's daily quota on the fallback model the coach may go, as a share
    #: of the limit, counting live answers' requests too. The fallback is usually the live
    #: answers' own model, and an interview tomorrow morning needs the rest.
    coach_fallback_share: float = Field(default=0.5, ge=0.0, le=1.0)
    #: The most of each key's daily pre-answer requests (`answer_quick_provider`, Groq by
    #: default) the coach's replays may bring it to, live interviews' requests included: a run
    #: replays dozens of asks, and on a free tier that is a day's tokens that interviews need.
    #: The daily figure is learned when a key first hits its cap; until then the replays spend
    #: one key at a time. 1 means no limit.
    coach_quick_share: float = Field(default=0.5, ge=0.0, le=1.0)
    #: The fallback model's requests per key per day. 0 means learn it from the provider, which
    #: says when the limit is hit; until then the coach spends one key at a time, so learning it
    #: costs one key's day rather than all of them. Set it to skip that after a restart.
    coach_fallback_daily_limit: int = Field(default=0, ge=0)

    @field_validator(
        "answer_max_tokens",
        "answer_quick_max_tokens",
        "screen_max_tokens",
        "screen_answer_max_tokens",
        mode="before",
    )
    @classmethod
    def _blank_is_no_cap(cls, value: object) -> object:
        # An empty string has to mean "no cap", the way blanking `answer_reasoning_effort`
        # drops that parameter: it is what an operator clearing the field in a form sends, and
        # without this it would be a validation error instead.
        return blank_means_unset(value)

    @field_validator("groq_api_keys", "openrouter_api_keys", "gemini_api_keys", mode="before")
    @classmethod
    def _split_keys(cls, value: object) -> object:
        return split_keys(value)

    def provider_api_keys(self, provider: str) -> tuple[str, ...]:
        """Every key configured for ``provider``, in rotation order."""
        if provider not in ANSWER_PROVIDERS:
            return ()
        return tuple(getattr(self, f"{provider}_api_keys"))

    def _provider_config(
        self, provider: str, *, base_url: str, model: str, default_model: str = ""
    ) -> tuple[str, tuple[str, ...], str]:
        """``(base_url, api_keys, model)`` for one provider, or blanks when off.

        Shared by both answer stages: the pre-answer resolves through the same table, the same
        alias-bearing key field and the same override precedence as the answer proper, so a
        provider added to ANSWER_PROVIDERS is available to both without a second copy of this.
        """
        if provider == "off":
            return "", (), ""
        provider_base, provider_model = ANSWER_PROVIDERS[provider]
        return (
            base_url or provider_base,
            self.provider_api_keys(provider),
            model or default_model or provider_model,
        )

    def answer_provider_config(self) -> tuple[str, tuple[str, ...], str]:
        """``(base_url, api_keys, model)`` for the selected provider, or blanks when off."""
        return self._provider_config(
            self.answer_provider,
            base_url=self.answer_base_url,
            model=self.answer_model,
            default_model=ANSWER_DEFAULT_MODELS.get(self.answer_provider, ""),
        )

    def answer_quick_provider_config(self) -> tuple[str, tuple[str, ...], str]:
        """The same, for the pre-answer stage."""
        return self._provider_config(
            self.answer_quick_provider,
            base_url=self.answer_quick_base_url,
            model=self.answer_quick_model,
            default_model=ANSWER_QUICK_DEFAULT_MODELS.get(self.answer_quick_provider, ""),
        )

    def coach_provider_config(self) -> tuple[str, tuple[str, ...], str]:
        """The same, for the Interview Coach's own requests."""
        return self._provider_config(
            self.coach_provider,
            base_url="",
            model=self.coach_model,
            default_model=COACH_DEFAULT_MODELS.get(self.coach_provider, ""),
        )

    def coach_fallback_model_name(self) -> str:
        """The coach's fallback model, or "" for none."""
        if self.coach_fallback_model.strip().lower() == "off":
            return ""
        return self.coach_fallback_model or COACH_FALLBACK_DEFAULT_MODELS.get(
            self.coach_provider, ""
        )

    def screen_provider_config(self) -> tuple[str, tuple[str, ...], str]:
        """The same, for screen analysis."""
        return self._provider_config(
            self.screen_provider,
            base_url=self.screen_base_url,
            model=self.screen_model,
            default_model=SCREEN_DEFAULT_MODELS.get(self.screen_provider, ""),
        )

    def answer_fallback_provider_config(self) -> tuple[str, tuple[str, ...], str]:
        """The same, for the fallback answer."""
        return self._provider_config(
            self.answer_fallback_provider,
            base_url=self.answer_fallback_base_url,
            model=self.answer_fallback_model,
            default_model=ANSWER_FALLBACK_DEFAULT_MODELS.get(self.answer_fallback_provider, ""),
        )

    def screen_answer_provider_config(self) -> tuple[str, tuple[str, ...], str]:
        """The same, for an answer from the screen."""
        return self._provider_config(
            self.screen_answer_provider,
            base_url=self.screen_answer_base_url,
            model=self.screen_answer_model,
            default_model=SCREEN_ANSWER_DEFAULT_MODELS.get(self.screen_answer_provider, ""),
        )

    def screen_answer_is_distinct(self) -> bool:
        """Whether a screen ask would call something other than the normal answer does."""
        screen = self.screen_answer_provider_config()
        primary = self.answer_provider_config()
        return (screen[0], screen[2]) != (primary[0], primary[2])

    def answer_fallback_is_distinct(self) -> bool:
        """Whether the fallback would call something other than the answer proper does.

        Falling back to the same provider and model would only send the same slow or failing
        request twice.
        """
        fallback = self.answer_fallback_provider_config()
        primary = self.answer_provider_config()
        return (fallback[0], fallback[2]) != (primary[0], primary[2])

    def answers_enabled(self) -> bool:
        # Primary only: this is what /healthz and the client's hotkey hang off, and a
        # pre-answer with no answer behind it is not a configuration we serve.
        return bool(self.answer_provider_config()[1])

    def quick_answers_enabled(self) -> bool:
        return bool(self.answer_quick_provider_config()[1])


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="MS_", env_file=".env", extra="ignore", frozen=True
    )

    # ------------------------------------------------------------------ http
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "info"

    # ------------------------------------------------------------------ whisper
    # Defaults are tuned for a CPU-only box. `int8` is not automatically the fastest choice:
    # without AVX-512/VNNI the int8 GEMM falls back to an AVX2 path, so on some hosts
    # `int8_float32` or even `float32` wins. Run `scripts/bench.py` and set these per host.
    whisper_model: str = "base"
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"
    #: 0 lets CTranslate2 pick (it maps to intra_threads).
    whisper_cpu_threads: int = 0
    #: Maps to CTranslate2 inter_threads: how many transcriptions may run at once.
    #: One client already needs 2 (mic + speaker).
    whisper_num_workers: int = 2
    whisper_download_root: str | None = None
    whisper_local_files_only: bool = False

    #: Pin the language. `None` means auto-detect, which costs an extra encoder pass per
    #: utterance and lets the detected language flip around between utterances.
    language: str | None = "en"
    #: 1 is roughly twice as fast as 5 on CPU for the ~1-7s utterances we send.
    beam_size: int = 1
    #: Whisper's default is a 6-step temperature fallback ladder, i.e. up to 6 re-decodes of a
    #: single bad clip -- the single worst tail-latency risk in the pipeline. Keep it at [0.0].
    temperatures: list[float] = Field(default_factory=lambda: [0.0])
    #: We already know each utterance's time range from the VAD, so skip timestamp tokens.
    without_timestamps: bool = True
    #: Carrying the previous text as a prompt helps continuity but whisper-small frequently
    #: echoes the prompt back as output on short clips. Off by default; >0 enables it.
    prompt_tail_chars: int = 0

    # ------------------------------------------------------------------ segmentation
    #: webrtcvad aggressiveness 0-3. 3 is very trigger-happy on music, and loopback audio is
    #: full of music/notification sounds, so 2 is the sane default.
    vad_mode: int = 2
    vad_frame_ms: int = 20
    #: Trailing silence that ends an utterance.
    hangover_ms: int = 600
    #: Audio kept from before speech onset, so we do not clip the first consonant.
    preroll_ms: int = 300
    #: Utterances shorter than this are dropped: whisper hallucinates on them.
    min_utterance_ms: int = 250
    #: Past this much speech, cut at the next short pause instead of waiting for `hangover_ms`.
    soft_flush_ms: int = 4500
    soft_flush_pause_ms: int = 200
    #: Hard cut, so a continuous monologue still produces output on a bounded schedule.
    max_utterance_ms: int = 7000
    #: Treat a forward gap larger than this as a discontinuity (reset) rather than inserting
    #: silence to cover it.
    max_gap_ms: int = 2000
    #: No frames for this long on a source -> force-flush whatever is pending, so the last
    #: sentence is not lost when a client dies mid-utterance.
    idle_flush_ms: int = 5000
    # What counts as speech, beyond webrtcvad's word for it (see VadSegmenter). Without these
    # a laptop mic in an ordinary room never stops "speaking": clicks and rustle hold every
    # utterance open to `max_utterance_ms`, whisper falls behind on both channels and drops
    # audio, and it writes a line for each noise clip.
    #: A speech frame must be this far above the room's background level...
    vad_min_snr_db: float = 10.0
    #: ...and never below this, which is -60 dBFS (the scale is 10*log10 of the mean square
    #: of int16 samples). Matters when the browser's noise suppression gates the background to
    #: digital silence, which would otherwise make anything at all "above the background".
    vad_min_level_db: float = 30.0
    #: The background is the quietest moment in this much recent audio.
    vad_noise_window_ms: int = 3000
    #: A frame counts only with at least `vad_vote_min` speech frames among the last
    #: `vad_vote_frames`: a click is one or two frames, a syllable five or more. 1/1 turns it off.
    vad_vote_frames: int = 5
    vad_vote_min: int = 3
    #: An utterance must begin on a pitched frame (normalised autocorrelation at a voice pitch
    #: of at least this) and hold `vad_min_pitched_ms` of them, or it is dropped as noise.
    #: Vowels measure 0.6-0.9; room noise, rustle and breath under 0.3. 0 turns it off.
    vad_min_periodicity: float = 0.5
    vad_min_pitched_ms: int = 100

    # ------------------------------------------------------------------ hallucination filter
    max_no_speech_prob: float = 0.6
    min_avg_logprob: float = -1.0
    max_compression_ratio: float = 2.4
    #: Texts that whisper emits over near-silence, compared case/punctuation-insensitively.
    hallucination_denylist: list[str] = Field(
        default_factory=lambda: [
            "thank you",
            "thanks for watching",
            "thank you for watching",
            "please subscribe",
            "subtitles by the amara.org community",
            "you",
            "bye",
            "okay",
            "ok",
            "mm",
            "mhm",
            "uh",
            "um",
            "[music]",
            "(music)",
        ]
    )
    #: Suppress a final that repeats the immediately preceding final on the same source.
    suppress_immediate_repeat: bool = True

    # ------------------------------------------------------------------ partials
    # ------------------------------------------------------------------ live captions
    #: How text appears while someone is still talking.
    #:
    #: `streaming` (default) runs a streaming Zipformer transducer that emits tokens as audio
    #: arrives -- measured ~0.3s from spoken word to text, updating every 160ms, which is the
    #: behaviour Teams and Meet have. Needs the model: `python server/src/fetch_models.py`.
    #:
    #: `whisper` re-transcribes the in-progress utterance with `partial_model` about once a
    #: second. No download, but ~0.5s latency and text arrives in clumps, because whisper pads
    #: every inference to a 30-second window and so costs the same however little audio is new.
    #:
    #: `off` shows only the accurate finals, ~4s after each speaker stops.
    caption_engine: Literal["streaming", "whisper", "off"] = "streaming"

    #: Directory holding the downloaded caption models.
    caption_model_dir: str = "models"
    #: Subdirectory of `caption_model_dir`; see `fetch_models.py --list` for the alternatives.
    caption_model: str = (
        "sherpa-onnx-x-asr-160ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05"
    )
    #: Intra-op threads for the streaming model. Measured optimum is 2; 4 is *slower*
    #: (RTF 0.074 vs 0.048) because the ops are small. Parallelism comes from concurrent
    #: sources, not from this.
    caption_num_threads: int = 2
    #: Threads available for decode calls across all sources.
    caption_workers: int = 2
    #: `greedy_search` output is append-only, which is what lets committed caption text stay
    #: put. `modified_beam_search` can rewrite the whole hypothesis.
    caption_decoding_method: str = "greedy_search"

    #: Only used by the `whisper` caption engine.
    partial_model: str = "tiny"
    partial_compute_type: str = "int8"
    partial_interval_ms: int = 400
    partial_min_speech_ms: int = 300

    # ------------------------------------------------------------------ echo suppression
    #: Laptop speakers mean the mic hears the remote participants, so the same sentence gets
    #: transcribed on both sources and printed as both "They:" and "You:".
    echo_suppression: bool = True
    #: Fraction of a mic utterance that must overlap known speaker speech to be a candidate.
    echo_overlap_ratio: float = 0.6
    #: Token-level Jaccard similarity against a nearby "They:" line required to suppress.
    echo_jaccard: float = 0.5
    #: Alternative to Jaccard for short fragments: the share of the mic line's words that
    #: also appear in the nearby "They:" line.
    echo_containment: float = 0.85
    #: Character similarity at which two words count as the same word for both thresholds
    #: above. Echoed audio is degraded, so the mic transcript says "administrated" where the
    #: speaker channel said "administered"; without this the duplicate scores too low to
    #: suppress. Set to 0 to require exact words.
    echo_token_fuzz: float = 0.8
    #: Upper bound on how long a candidate mic final is held while the overlapping speaker
    #: utterance finishes transcribing. Normally the wait ends as soon as that utterance comes
    #: back, so this cap only bites when the speaker channel is badly backed up. It has to
    #: exceed one transcription (several seconds on CPU) or echoes slip through unchecked.
    echo_hold_ms: int = 6000
    echo_window_s: float = 3.0
    #: The acoustic test (see `echo.py`): a mic utterance is an echo when its loudness envelope
    #: follows the speaker channel's this closely (Pearson r), whatever its text says. Needs a
    #: client that stamps both sources from one clock, as the desktop client does; with any
    #: other, the envelopes never line up and only the text test applies.
    #:
    #: Tuned on simulated laptop-speaker echo (real speech through a band-limited, clipping
    #: speaker, a room, noise suppression and AGC): 0.7 over at least half a second, at a
    #: delay of -100..+300 ms, caught 87% of echo utterances and cost 2% of the user's own
    #: speech -- almost all of it in utterances that were mostly echo anyway.
    echo_acoustic: bool = True
    echo_acoustic_correlation: float = 0.7
    #: Shorter stretches are left to the text test: two unrelated voices can line up by chance
    #: over a few syllables.
    echo_acoustic_min_ms: int = 500
    #: How much later the mic may hear the echo than the speaker channel carried it: output
    #: buffer, room and capture latency. Measured at 40 ms on a real laptop.
    echo_acoustic_max_lag_ms: int = 300
    #: And how much *earlier*: physically impossible, but the two capture paths do not have
    #: identical latency. Every lag outside this window is a chance match, not an echo.
    echo_acoustic_lead_ms: int = 100
    #: The per-frame echo gate (see `EchoGate` in echo.py): once the acoustic test has heard
    #: echo in a meeting, mic frames that are no louder than echo usually is, while the meeting
    #: audio is playing, are not speech. This is what keeps the interviewer's voice off your
    #: line when it is never transcribed on theirs. Needs `echo_acoustic`.
    echo_gate: bool = True
    #: How much louder than the learned echo level a frame must be to count as your voice.
    #: Lower keeps more of what you say over the interviewer; higher catches more echo. In
    #: simulation (real speech, laptop-speaker echo at -3 to -20 dB, with and without gain
    #: control), 6 left 2-4 s of echo per minute, nearly all of it before the gate armed, and
    #: kept 99% of speech talked over the interviewer.
    echo_gate_margin_db: float = 6.0
    #: The gate stays armed this long after echo was last heard, so a long answer of yours
    #: does not disarm it before the interviewer speaks again.
    echo_gate_hold_s: float = 180.0
    #: Strict mode, for while the gate is armed: a mic line said mostly over the meeting audio
    #: (`echo_strict_overlap` of it) is dropped, and its live caption hidden, even when the
    #: tests above cannot tell it is echo. Some echo slips past them every few minutes on
    #: laptop speakers; this stops it, at the price of anything you say over the interviewer
    #: until you switch to headphones -- which disarms it, since no echo is heard any more.
    echo_strict: bool = True
    echo_strict_overlap: float = 0.5

    # ------------------------------------------------------------------ backpressure
    #: Utterances queued per source before the oldest is dropped (and the client warned).
    pending_per_source: int = 3

    # ------------------------------------------------------------------ persistence
    # Both URLs are unset by default, and unset means off: no store is configured, the server
    # keeps no transcript, and every path behaves exactly as it did before this section
    # existed -- an ask answers from the transcript the client sent, /healthz reports `null`
    # for both, and nothing here can fail a session. The same policy as answers and captions,
    # for the same reason: a store is an enhancement, and an enhancement that can take down a
    # live interview is not one.
    #
    # The two are independent. Redis alone gives a transcript that survives a reconnect but
    # not a restart; Postgres alone records meetings, asks and answers but no transcript
    # turns, because the snapshot is written *from* the Redis stream.

    #: `postgresql+asyncpg://user:pass@host:5432/meetings`. A bare `postgresql://` or
    #: `postgres://` is rewritten to the asyncpg driver below, because that is what every other
    #: tool prints and nobody remembers the suffix. Note that asyncpg does not speak libpq's
    #: query parameters: `?sslmode=require` is ignored and you want `?ssl=true`. Never logged
    #: as-is -- see `database_url_safe`.
    database_url: str | None = None

    #: `redis://host:6379/0`. The live transcript lives here and only here across a reconnect,
    #: which is what makes the server rather than the client the owner of the interview. Run it
    #: with `maxmemory-policy noeviction`: a 3-hour meeting is well under a megabyte, and an
    #: evicted transcript is a silently truncated prompt rather than an error. The server
    #: probes the policy at startup and warns.
    redis_url: str | None = None

    #: Namespace for every key, so a shared Redis is safe. Keys are
    #: `<prefix>:m:<meeting uuid>:...` and never contain client-supplied text -- the meeting
    #: uuid is a uuid5 of the client's session_id, so an arbitrary string from a hello can
    #: never become part of a key.
    redis_prefix: str = "ms"

    #: Small on purpose: one process, one meeting at a time, and two of these are for the
    #: background writer. A large pool here would only delay discovering the database is gone.
    db_pool_size: int = 5
    #: Bounds the connect at the start of a meeting, which is the one place a client waits on
    #: us. Fail fast and degrade instead of holding the handshake open.
    db_connect_timeout_s: float = 5.0
    #: Passed to asyncpg as a server setting, so a pathological query cannot pin a connection
    #: the writer needs. Every write here is a single-row insert; 5s is already absurd.
    db_statement_timeout_ms: int = 5000

    #: How long the live transcript survives in Redis after the last turn, refreshed on every
    #: append. A day, so a laptop that slept through lunch still finds its interview. The
    #: durable copy is in Postgres and does not expire.
    transcript_ttl_s: int = 86400

    #: How long a live caption counts as "still speaking" when a prompt is rendered. Mirrors
    #: the client's ASK_PARTIAL_TTL_S. Named `transcript_partial_*` to keep it clear of
    #: `partial_model` and friends, which belong to the whisper caption engine.
    transcript_partial_ttl_s: float = 8.0

    #: Turns read from the end of the stream at ask time, before any character trimming.
    #: Mirrors the client's ASK_CONTEXT_TURNS. A bound on the *read*, not on what is stored:
    #: every turn is stored untrimmed, and a long meeting should not be fully deserialised and
    #: rendered only for `recent_transcript` to discard most of it.
    transcript_max_turns: int = 200

    #: Hard bound on resolving a transcript at ask time. The resolve sits immediately before
    #: the pre-answer task is spawned, and every millisecond there is one the candidate spends
    #: in silence (see Session._run_ask), so a slow or blackholed store falls back to whatever
    #: the client sent rather than being waited for. With the in-process mirror warm this never
    #: fires; it is here for the ask right after a reconnect, and for a dead store.
    transcript_read_timeout_s: float = 0.5

    #: The incremental snapshot: turns are copied from Redis into Postgres every this many
    #: appends, or every `transcript_flush_interval_s`, whichever comes first, plus once at
    #: close. So a SIGKILL costs seconds of transcript rather than the whole meeting, which is
    #: the entire reason this is not a close-time-only write.
    transcript_flush_turns: int = 20
    transcript_flush_interval_s: float = 15.0

    #: Bounds the close-time flush. uvicorn's graceful shutdown is 10s and the drain loop has
    #: already spent some of it, so this has to stay well under that -- otherwise the last
    #: turns are lost anyway, which is the exact failure the incremental flush prevents.
    persist_close_timeout_s: float = 5.0

    #: At startup, close the connections a previous process left open. A server stopped or
    #: killed in the seconds it spends finishing a session never records its end, and the
    #: session then shows as live for good. With this on, each one is closed as of its last
    #: activity, with any transcript lines still in Redis copied over first. Turn it off when
    #: several servers share one database: a connection open on another is not stale.
    close_stale_on_startup: bool = True

    #: Writes queued for the background writer before the oldest is dropped. Nothing on the
    #: audio or answer path may block on a database, so every write from those paths is a
    #: put_nowait and this is the overflow bound -- the same policy, and the same reasoning, as
    #: `_send` and the caption frame queue in session.py.
    persist_queue_size: int = 512

    #: Record what the pipeline throws away: echo-suppressed mic finals, hallucination-filtered
    #: text, prompt echoes, and utterances dropped under overload. All four are heuristic
    #: decisions that delete something a human actually said, and none of them is tunable
    #: without the data. Turn it off if you would rather not keep it.
    persist_discarded: bool = True

    #: Per-command and connect bounds on Redis. Low on purpose: the alternative to failing
    #: fast here is a hung ask, and a hung ask is worse than a transcript read that falls back.
    redis_socket_timeout_s: float = 1.0
    redis_connect_timeout_s: float = 1.0

    #: How often the background probe refreshes what /healthz reports about the two stores.
    #: /healthz never does I/O itself: it is polled, and a blackholed Redis must not hang it.
    health_probe_interval_s: float = 30.0

    # ------------------------------------------------------------------ the admin API
    # The answer settings above can also be stored in Postgres and changed over HTTP without a
    # restart -- see `llm_config.py` and `routes/config.py`. That needs a login, and the login
    # needs the `users` table, so the whole admin API exists only where `database_url` is set.
    #
    # Nothing in this section is itself overridable through that API: auth configuration
    # editable through the thing it guards is a footgun, so these stay environment-only.

    #: How often the stored answer configuration is re-read, so a change made outside this
    #: process -- by hand in psql, by a migration script, by another deployment of this server
    #: against the same database -- is picked up without a restart. A write through this
    #: server's own API applies immediately and does not wait for the next tick.
    #:
    #: A minute, because the thing it is racing is a human editing a row, and nothing here is
    #: urgent enough to poll faster: the read is one indexed row, but it is still a connection
    #: the writer could be using. The tick does nothing at all when the row has not changed --
    #: no log line, no engine rebuilt, no revision -- so the steady state is silent.
    #:
    #: 0 turns it off, and the row is then read exactly once, at startup.
    llm_config_reload_interval_s: float = 60.0

    #: How long a bearer token from `POST /v1/auth/login` lasts. Twelve hours, which is a
    #: working day: long enough not to interrupt a day of tuning, short enough that a token
    #: left in a shell history stops working by tomorrow. Logout revokes immediately, so this
    #: is the bound on a token nobody remembers to revoke.
    auth_token_ttl_s: int = 43200

    #: Whether `POST /v1/auth/signup` works, which is how the desktop client creates an account.
    #:
    #: On by default, because a client with a sign-up screen that 403s is worse than no screen,
    #: and because the accounts it makes are `role="user"`: they may read and delete *their own*
    #: sessions (`routes/sessions.py`) and read the answer settings, and nothing else. An admin
    #: is still only made by `adduser.py` or by another admin.
    #:
    #: Turn it off on a server reachable by anybody you would not hand an account to. What it
    #: costs is self-service: an operator then creates accounts through the users API, and the
    #: client hides the tab -- it reads this off `/healthz` rather than discovering it by being
    #: refused.
    signup_enabled: bool = True
    #: Whether an account made by signing up waits for an admin to approve it before it can log
    #: in (the dashboard's Users page). On by default: with it, an open sign-up page lets anyone
    #: ask for an account rather than have one. Accounts an admin creates are approved anyway.
    signup_requires_approval: bool = True

    #: Where the built dashboard lives -- `dashboard/dist` after `npm run build`. Unset means
    #: this process serves the API only, which is also what a development setup wants: Vite
    #: serves the app on its own port and proxies `/v1` here, so there is nothing to rebuild
    #: between edits.
    #:
    #: Serving it from this process rather than a static host is what keeps the dashboard on the
    #: same origin as the API, and so keeps CORS, a preflight per write and a cross-site bearer
    #: token out of the design entirely. See `routes/dashboard.py`.
    dashboard_dir: str = ""

    # --- database backups to Mega, run by this process (see `backup.py`)

    #: How often the database is backed up to Mega while the server runs. Ten minutes; 0 turns
    #: it off. The first backup runs a minute after startup. Backups also need `database_url`
    #: and both Mega settings below; without them the loop logs once that it is off.
    backup_interval_s: float = 600.0
    #: The Mega account the backups go to. The password is a SecretStr so it never shows up in
    #: a repr or a log line; the .env holding it should be chmod 600.
    mega_email: str = ""
    mega_password: SecretStr = SecretStr("")
    #: How many older backups the Mega Rubbish Bin keeps; older ones are deleted. 144 is a day.
    mega_keep: int = Field(default=144, ge=0)

    def backup_enabled(self) -> bool:
        return bool(
            self.backup_interval_s > 0
            and self.database_url
            and self.mega_email.strip()
            and self.mega_password.get_secret_value()
        )

    def dashboard_enabled(self) -> bool:
        return bool(self.dashboard_dir)

    def persistence_enabled(self) -> bool:
        """Whether the durable half (Postgres) is configured."""
        return bool(self.database_url)

    def transcript_store_enabled(self) -> bool:
        """Whether the live half (Redis) is configured, and so whether the server owns the
        transcript on this build. The client is told, in `ready`: it cannot infer it, because
        "the server kept nothing" and "the server kept it and will use it" look identical from
        the outside.
        """
        return bool(self.redis_url)

    def database_url_safe(self) -> str | None:
        """The URL with the password replaced, for the one log line that mentions it.

        A connection string is the one setting in this file that is a credential, and it ends
        up in startup logs, error paths and `/healthz` debugging. Redact it once, here, rather
        than hope every call site remembers.
        """
        if not self.database_url:
            return None
        split = urlsplit(self.database_url)
        if split.password is None:
            return self.database_url
        host = split.hostname or ""
        if split.port:
            host = f"{host}:{split.port}"
        return urlunsplit(split._replace(netloc=f"{split.username or ''}:***@{host}"))

    def caption_model_path(self) -> Path:
        return Path(self.caption_model_dir) / self.caption_model

    def caption_model_available(self) -> bool:
        return (self.caption_model_path() / "tokens.txt").exists()

    @field_validator("vad_frame_ms")
    @classmethod
    def _check_vad_frame_ms(cls, value: int) -> int:
        # Caught here so a bad value fails at startup rather than when the first client
        # connects and the segmenter refuses to build.
        if value not in (10, 20, 30):
            raise ValueError("MS_VAD_FRAME_MS must be 10, 20 or 30 (a webrtcvad constraint)")
        return value

    @field_validator("database_url", "redis_url", mode="before")
    @classmethod
    def _blank_is_off(cls, value: object) -> object:
        # `MS_DATABASE_URL=` in a .env has to mean "off", not an empty string that later fails
        # to connect. Same reasoning as `_blank_is_no_cap` above: a commented-out line and a
        # blank one should behave the same way.
        return blank_means_unset(value)

    @field_validator("database_url", mode="before")
    @classmethod
    def _asyncpg_driver(cls, value: object) -> object:
        # Every tool, dashboard and connection string in the world prints `postgresql://`, and
        # SQLAlchemy routes that to psycopg2 -- a *blocking* driver, on the event loop that
        # also runs the real-time audio path. Rewrite it rather than make this a startup
        # failure the operator has to decode.
        if isinstance(value, str):
            for scheme in ("postgresql://", "postgres://"):
                if value.startswith(scheme):
                    return f"postgresql+asyncpg://{value[len(scheme) :]}"
        return value

    @field_validator("vad_vote_min")
    @classmethod
    def _check_vote(cls, value: int, info) -> int:
        frames = info.data.get("vad_vote_frames", 1)
        if not 1 <= value <= frames:
            raise ValueError("MS_VAD_VOTE_MIN must be between 1 and MS_VAD_VOTE_FRAMES")
        return value

    @field_validator("vad_mode")
    @classmethod
    def _check_vad_mode(cls, value: int) -> int:
        if not 0 <= value <= 3:
            raise ValueError("MS_VAD_MODE must be between 0 and 3")
        return value

    def resolved_language(self) -> str | None:
        if self.language in (None, "", "auto"):
            return None
        return self.language
