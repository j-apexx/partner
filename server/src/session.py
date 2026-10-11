"""Per-connection session state.

One :class:`Session` per WebSocket, owning **both** sources. Keeping them together is what
makes echo suppression possible at all (it needs to correlate the two channels) and avoids a
cross-connection session registry with join races and TTL reaping.

Concurrency shape:

* the WebSocket receive loop only ever calls :meth:`on_audio`, which is synchronous and cheap;
* one worker task per source drains that source's pending utterances in order;
* everything outbound goes onto :attr:`out`, drained by a single writer task in the route,
  because Starlette's ``WebSocket`` is not safe for concurrent sends.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections import deque
from dataclasses import dataclass, field

from config import Settings
from echo import EchoSuppressor
from filters import HallucinationFilter, normalize_text
from meeting_protocol import SAMPLE_RATE, SOURCE_MIC, SOURCE_NAMES, SOURCE_SPEAKER
from segmenter import Utterance, VadSegmenter
from stabilizer import LocalAgreement
from transcriber import Transcriber, pcm_to_float32

logger = logging.getLogger(__name__)

OUT_QUEUE_SIZE = 256
_WATCHDOG_INTERVAL = 0.5


@dataclass
class SourceState:
    source: int
    segmenter: VadSegmenter
    pending: deque[Utterance]
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    seq: int = 0
    last_frame_at: float = 0.0
    prompt_tail: str = ""
    partial_busy: bool = False
    #: Start sample of the utterance the stabilizer is tracking, so its state follows the
    #: utterance rather than the (much later) arrival of a final.
    partial_anchor: int = -1
    stabilizer: LocalAgreement = field(default_factory=LocalAgreement)
    #: An utterance popped from `pending` and currently in the model. Shutdown has to wait for
    #: this too, otherwise the last sentence of the meeting is cancelled mid-transcription.
    busy: bool = False
    #: Timeline position (seconds) this source has been fully transcribed up to. Echo
    #: suppression waits on it so it can compare a mic line against the speaker line that
    #: actually overlaps it.
    completed_through: float = 0.0

    @property
    def idle(self) -> bool:
        return not self.pending and not self.busy


class Session:
    def __init__(
        self,
        *,
        session_id: str,
        settings: Settings,
        transcriber: Transcriber,
        sources: list[int],
        partial_transcriber: Transcriber | None = None,
    ) -> None:
        self.session_id = session_id
        self.settings = settings
        self.transcriber = transcriber
        self.partial_transcriber = partial_transcriber
        self.out: asyncio.Queue[dict] = asyncio.Queue(maxsize=OUT_QUEUE_SIZE)
        self.language = settings.resolved_language()

        self._filter = HallucinationFilter(
            max_no_speech_prob=settings.max_no_speech_prob,
            min_avg_logprob=settings.min_avg_logprob,
            max_compression_ratio=settings.max_compression_ratio,
            denylist=settings.hallucination_denylist,
            suppress_immediate_repeat=settings.suppress_immediate_repeat,
        )
        self._echo = (
            EchoSuppressor(
                overlap_ratio=settings.echo_overlap_ratio,
                jaccard=settings.echo_jaccard,
                containment=settings.echo_containment,
                window_s=settings.echo_window_s,
            )
            if settings.echo_suppression
            else None
        )
        self._echo_warned = False

        self._sources: dict[int, SourceState] = {s: self._make_source(s) for s in sources}
        self._tasks: list[asyncio.Task] = []
        self._closing = False

    def _make_source(self, source: int) -> SourceState:
        s = self.settings
        return SourceState(
            source=source,
            segmenter=VadSegmenter(
                source,
                vad_mode=s.vad_mode,
                frame_ms=s.vad_frame_ms,
                hangover_ms=s.hangover_ms,
                preroll_ms=s.preroll_ms,
                min_utterance_ms=s.min_utterance_ms,
                soft_flush_ms=s.soft_flush_ms,
                soft_flush_pause_ms=s.soft_flush_pause_ms,
                max_utterance_ms=s.max_utterance_ms,
                max_gap_ms=s.max_gap_ms,
            ),
            pending=deque(maxlen=s.pending_per_source),
        )

    # ------------------------------------------------------------------ lifecycle

    async def start(self) -> None:
        for state in self._sources.values():
            self._tasks.append(
                asyncio.create_task(
                    self._worker(state), name=f"transcribe-{SOURCE_NAMES[state.source]}"
                )
            )
            if self.settings.enable_partials and self.partial_transcriber is not None:
                self._tasks.append(
                    asyncio.create_task(
                        self._partial_loop(state), name=f"partial-{SOURCE_NAMES[state.source]}"
                    )
                )
        self._tasks.append(asyncio.create_task(self._watchdog(), name="idle-watchdog"))

    async def close(self, drain_timeout: float = 20.0) -> None:
        """Flush pending audio, let the queued utterances finish, then stop."""
        self._closing = True
        for state in self._sources.values():
            utterance = state.segmenter.flush("flush")
            if utterance is not None:
                self._enqueue(state, utterance)
            state.wake.set()

        deadline = time.monotonic() + drain_timeout
        while time.monotonic() < deadline:
            if all(s.idle for s in self._sources.values()):
                break
            await asyncio.sleep(0.05)

        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._tasks.clear()

    # ------------------------------------------------------------------ inbound

    def on_audio(self, source: int, sample_index: int, pcm: memoryview | bytes) -> None:
        state = self._sources.get(source)
        if state is None:
            # A source the client did not announce in its hello; accept it anyway.
            state = self._sources[source] = self._make_source(source)
            self._tasks.append(
                asyncio.create_task(
                    self._worker(state), name=f"transcribe-{SOURCE_NAMES.get(source, source)}"
                )
            )
        state.last_frame_at = time.monotonic()
        for utterance in state.segmenter.feed(pcm, sample_index):
            self._enqueue(state, utterance)

    def on_flush(self, source: int | None = None) -> None:
        targets = self._sources.values() if source is None else [self._sources[source]]
        for state in targets:
            utterance = state.segmenter.flush("flush")
            if utterance is not None:
                self._enqueue(state, utterance)

    def on_source_restart(self, source: int) -> None:
        state = self._sources.get(source)
        if state is None:
            return
        utterance = state.segmenter.flush("flush")
        if utterance is not None:
            self._enqueue(state, utterance)
        state.segmenter.reset(hard=True)
        state.prompt_tail = ""

    # ------------------------------------------------------------------ outbound

    def _send(self, message: dict) -> None:
        try:
            self.out.put_nowait(message)
        except asyncio.QueueFull:
            logger.warning("session %s: outbound queue full, dropping message", self.session_id)

    def warn(self, code: str, message: str, source: int | None = None) -> None:
        payload: dict = {"type": "warning", "code": code, "message": message}
        if source is not None:
            payload["source"] = source
        self._send(payload)

    def _enqueue(self, state: SourceState, utterance: Utterance) -> None:
        if len(state.pending) == state.pending.maxlen:
            # Dropping the oldest keeps the transcript close to real time; dropping silently
            # would just look like the server losing words, so tell the client.
            state.pending.popleft()
            self.warn(
                "overload",
                "server is behind: dropped an utterance. Try a smaller MS_WHISPER_MODEL.",
                state.source,
            )
        state.pending.append(utterance)
        state.wake.set()

    # ------------------------------------------------------------------ workers

    async def _worker(self, state: SourceState) -> None:
        while True:
            if not state.pending:
                state.wake.clear()
                await state.wake.wait()
                continue
            utterance = state.pending.popleft()
            state.busy = True
            try:
                await self._transcribe_final(state, utterance)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("source %s: transcription failed", state.source)
                self._send(
                    {
                        "type": "error",
                        "code": "transcribe_failed",
                        "message": "transcription failed",
                    }
                )
            finally:
                # Advance the timeline even if the text was filtered out, so a mic worker
                # waiting on this source is never left hanging.
                state.completed_through = max(state.completed_through, utterance.end)
                state.busy = False

    async def _transcribe_final(self, state: SourceState, utterance: Utterance) -> None:
        audio = pcm_to_float32(utterance.pcm)
        result = await self.transcriber.transcribe(
            audio, language=self.language, prompt=state.prompt_tail or None
        )
        seq = state.seq
        state.seq += 1

        logger.debug(
            "source %s seq %d: %.2fs audio -> %.2fs transcribe (%s)",
            state.source,
            seq,
            utterance.duration,
            result.elapsed,
            utterance.reason,
        )

        text = self._filter.clean(state.source, result)
        if text and self._is_prompt_echo(state, text):
            logger.debug("source %s: dropping prompt echo: %s", state.source, text)
            text = ""
        if not text:
            return

        if state.source == SOURCE_MIC and self._echo is not None:
            if await self._maybe_suppress_echo(state, utterance, text):
                return
        if state.source == SOURCE_SPEAKER and self._echo is not None:
            self._echo.note_speaker_final(utterance.start, utterance.end, text)

        if self.settings.prompt_tail_chars > 0:
            state.prompt_tail = text[-self.settings.prompt_tail_chars :]

        self._send(
            {
                "type": "final",
                "source": state.source,
                "seq": seq,
                "text": text,
                "start": round(utterance.start, 3),
                "end": round(utterance.end, 3),
                "reason": utterance.reason,
            }
        )

    async def _await_speaker_catchup(self, speaker: SourceState, until: float) -> None:
        """Block until the speaker channel has been transcribed up to ``until`` seconds.

        Returns early once the speaker source has nothing queued, in flight, or in progress,
        because then nothing is coming that could cover this range. Capped by
        ``echo_hold_ms`` so a genuinely simultaneous mic line is never delayed indefinitely.
        """
        deadline = time.monotonic() + self.settings.echo_hold_ms / 1000
        while time.monotonic() < deadline:
            if speaker.completed_through >= until:
                return
            if speaker.idle and not speaker.segmenter.in_speech:
                return
            await asyncio.sleep(0.05)

    def _is_prompt_echo(self, state: SourceState, text: str) -> bool:
        if not state.prompt_tail:
            return False
        norm, prompt = normalize_text(text), normalize_text(state.prompt_tail)
        return bool(norm) and bool(prompt) and norm in prompt

    async def _maybe_suppress_echo(
        self, state: SourceState, utterance: Utterance, text: str
    ) -> bool:
        assert self._echo is not None
        speaker = self._sources.get(SOURCE_SPEAKER)
        if speaker is None:
            return False
        if not self._echo.overlaps_speaker_speech(
            utterance.start, utterance.end, speaker.segmenter.speech_intervals
        ):
            return False
        # There is overlapping speaker speech, but the speaker utterance that covers it is
        # very likely still inside the model -- transcription takes seconds, far longer than
        # any fixed hold worth imposing. So wait for that specific utterance to come back
        # rather than for a timeout. The wait happens on the mic worker, which also keeps
        # this source's output in order.
        if not self._echo.is_echo(utterance.start, utterance.end, text):
            await self._await_speaker_catchup(speaker, utterance.end)
            if not self._echo.is_echo(utterance.start, utterance.end, text):
                return False
        if not self._echo_warned:
            self._echo_warned = True
            self.warn(
                "echo",
                "your microphone is picking up the meeting audio; use headphones for a clean "
                "transcript",
                SOURCE_MIC,
            )
        return True

    # ------------------------------------------------------------------ partials

    async def _partial_loop(self, state: SourceState) -> None:
        assert self.partial_transcriber is not None
        interval = self.settings.partial_interval_ms / 1000
        while True:
            await asyncio.sleep(interval)
            if state.partial_busy or state.pending:
                continue
            if not getattr(self.partial_transcriber, "loaded", True):
                continue  # caption model still loading in the background
            pending = state.segmenter.pending()
            if pending is None:
                continue
            pcm, start_sample, voiced_ms = pending
            if voiced_ms < self.settings.partial_min_speech_ms:
                continue
            state.partial_busy = True
            try:
                result = await self.partial_transcriber.transcribe(
                    pcm_to_float32(pcm), language=self.language
                )
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("source %s: partial transcription failed", state.source)
                continue
            finally:
                state.partial_busy = False

            still_current = state.segmenter.pending()
            if still_current is None or still_current[1] != start_sample:
                continue  # the utterance already ended; its final supersedes this
            text = result.text.strip()
            if not text:
                continue

            # Stabilizer state belongs to one utterance. Key it on the utterance's start
            # sample rather than resetting when a final is emitted: that final arrives
            # seconds late, by which time the next utterance is already producing partials.
            if state.partial_anchor != start_sample:
                state.partial_anchor = start_sample
                state.stabilizer.reset()
            stable = state.stabilizer.update(text)
            if not stable.text:
                continue

            # No `seq`: the utterance this describes has not been counted yet, so the final
            # counter would be off by one. Partials are keyed by (source, start).
            self._send(
                {
                    "type": "partial",
                    "source": state.source,
                    "text": stable.text,
                    "committed": stable.committed,
                    "start": round(start_sample / SAMPLE_RATE, 3),
                    "end": round((start_sample + len(pcm) // 2) / SAMPLE_RATE, 3),
                }
            )

    # ------------------------------------------------------------------ watchdog

    async def _watchdog(self) -> None:
        """Force-flush a source that stopped sending, so the last sentence is never lost."""
        idle = self.settings.idle_flush_ms / 1000
        while True:
            await asyncio.sleep(_WATCHDOG_INTERVAL)
            if self._closing:
                return
            now = time.monotonic()
            for state in self._sources.values():
                if not state.last_frame_at or not state.segmenter.in_speech:
                    continue
                if now - state.last_frame_at >= idle:
                    logger.debug("source %s: idle, force-flushing", state.source)
                    utterance = state.segmenter.flush("idle")
                    if utterance is not None:
                        self._enqueue(state, utterance)
