"""Server configuration. Every field is settable via an ``MS_``-prefixed environment variable."""

from __future__ import annotations

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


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
    #: Live captions. A second, much smaller model re-transcribes the in-progress utterance
    #: so text appears while someone is still talking, instead of ~4s after they stop; the
    #: accurate `whisper_model` final then replaces it. Measured on an 8-vCPU CPU-only box:
    #: `tiny` takes ~0.55s per update against ~4s for `small`, which is what makes this
    #: viable at all. Set false to save the CPU and accept utterance-level latency.
    enable_partials: bool = True
    #: Must stay small: this runs several times per utterance, per source. Do not point it
    #: at `whisper_model`.
    partial_model: str = "tiny"
    partial_compute_type: str = "int8"
    #: Sleep between updates. The real cadence is this plus one inference (~0.55s for tiny).
    partial_interval_ms: int = 400
    #: Do not guess at a fragment shorter than this.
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

    @field_validator("vad_frame_ms")
    @classmethod
    def _check_vad_frame_ms(cls, value: int) -> int:
        # Caught here so a bad value fails at startup rather than when the first client
        # connects and the segmenter refuses to build.
        if value not in (10, 20, 30):
            raise ValueError("MS_VAD_FRAME_MS must be 10, 20 or 30 (a webrtcvad constraint)")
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
