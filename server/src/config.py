"""Server configuration. Every field is settable via an ``MS_``-prefixed environment variable."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

#: (base_url, default_model) per answer provider. All three speak the OpenAI chat-completions
#: dialect, so one engine drives them and the choice is a config string.
ANSWER_PROVIDERS: dict[str, tuple[str, str]] = {
    "groq": ("https://api.groq.com/openai/v1", "openai/gpt-oss-120b"),
    "openrouter": ("https://openrouter.ai/api/v1", "meta-llama/llama-3.3-70b-instruct"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-2.0-flash"),
}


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
    whisper_model: str = "small"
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
    #: Upper bound on how long a candidate mic final is held while the overlapping speaker
    #: utterance finishes transcribing. Normally the wait ends as soon as that utterance comes
    #: back, so this cap only bites when the speaker channel is badly backed up. It has to
    #: exceed one transcription (several seconds on CPU) or echoes slip through unchecked.
    echo_hold_ms: int = 6000
    echo_window_s: float = 3.0

    # ------------------------------------------------------------------ backpressure
    #: Utterances queued per source before the oldest is dropped (and the client warned).
    pending_per_source: int = 3

    # ------------------------------------------------------------------ answers
    # "What should I say?": the client sends its own prompt and its own transcript, and the
    # server streams back an answer. The server keeps no conversation state, so this section
    # is only about which provider to call and how patient to be with it.
    answer_provider: Literal["groq", "openrouter", "gemini", "off"] = "groq"
    #: Empty means the provider's default from ANSWER_PROVIDERS. Hosted model ids are retired
    #: on short notice; a dead one comes back 404, which is why that error names this setting.
    answer_model: str = ""
    #: Overrides the provider's base URL. For an OpenAI-compatible proxy or a local stand-in
    #: during testing, which is otherwise impossible to point this at.
    answer_base_url: str = ""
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
    #: OUTPUT_CONTRACT in answers.py), and how long the model may think to
    #: `answer_stall_timeout_s` below.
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
    #: A full answer is ~4600 characters (see OUTPUT_CONTRACT in answers.py), which streams in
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

    # The aliases bypass `env_prefix`, so each provider's conventional variable name works
    # as well as the MS_-prefixed one.
    groq_api_key: str | None = Field(
        default=None, validation_alias=AliasChoices("MS_GROQ_API_KEY", "GROQ_API_KEY")
    )
    openrouter_api_key: str | None = Field(
        default=None, validation_alias=AliasChoices("MS_OPENROUTER_API_KEY", "OPENROUTER_API_KEY")
    )
    gemini_api_key: str | None = Field(
        default=None, validation_alias=AliasChoices("MS_GEMINI_API_KEY", "GEMINI_API_KEY")
    )

    def answer_provider_config(self) -> tuple[str, str | None, str]:
        """``(base_url, api_key, model)`` for the selected provider, or blanks when off."""
        if self.answer_provider == "off":
            return "", None, ""
        base_url, default_model = ANSWER_PROVIDERS[self.answer_provider]
        key = getattr(self, f"{self.answer_provider}_api_key")
        return (
            self.answer_base_url or base_url,
            key,
            self.answer_model or default_model,
        )

    def answers_enabled(self) -> bool:
        return bool(self.answer_provider_config()[1])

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

    @field_validator("answer_max_tokens", mode="before")
    @classmethod
    def _blank_is_no_cap(cls, value: object) -> object:
        # `MS_ANSWER_MAX_TOKENS=` in a .env has to mean "no cap", the way blanking
        # `MS_ANSWER_REASONING_EFFORT` drops that parameter. Without this, an empty string
        # fails validation and the server will not start.
        if isinstance(value, str) and not value.strip():
            return None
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
