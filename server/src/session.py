"""Per-connection session state.

One :class:`Session` per WebSocket, owning **both** sources. Keeping them together is what
makes echo suppression possible at all (it needs to correlate the two channels) and avoids a
cross-connection session registry with join races and TTL reaping.

Concurrency shape:

* the WebSocket receive loop only ever calls :meth:`on_audio`, which is synchronous and cheap;
* one worker task per source drains that source's pending utterances in order;
* at most one answer task, spawned by :meth:`on_ask` and cancelled by the next ask;
* everything outbound goes onto :attr:`out`, drained by a single writer task in the route,
  because Starlette's ``WebSocket`` is not safe for concurrent sends.

The session holds no transcript. The client accumulates one (it receives every final and
partial anyway) and sends it with each ask, so an ask is unaffected by a reconnect -- which
builds a fresh session and would otherwise wipe the interview context mid-conversation.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from answers import AnswerEngine, AnswerError, compose_system_prompt
from captions import CaptionEngine, CaptionStream
from config import Settings
from echo import EchoSuppressor
from filters import HallucinationFilter, normalize_text
from meeting_protocol import SAMPLE_RATE, SOURCE_MIC, SOURCE_NAMES, SOURCE_SPEAKER
from segmenter import Utterance, VadSegmenter
from transcriber import Transcriber, pcm_to_float32

logger = logging.getLogger(__name__)

OUT_QUEUE_SIZE = 256
#: Audio frames that may wait for the caption decoder (~2s at 20ms frames).
CAPTION_QUEUE_FRAMES = 100
_WATCHDOG_INTERVAL = 0.5


@dataclass(slots=True)
class CaptionJob:
    """Either a frame of audio for the decoder, or a cut between caption segments."""

    audio: np.ndarray | None
    speaking: bool
    #: Sample index just past this frame. Unused on a cut.
    at_sample: int


@dataclass
class SourceState:
    source: int
    segmenter: VadSegmenter
    pending: deque[Utterance]
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    seq: int = 0
    last_frame_at: float = 0.0
    prompt_tail: str = ""
    #: Stateful caption decoder for this source. Fed straight from the audio path.
    captions: CaptionStream | None = None
    #: Frames waiting to go into the caption decoder. A queue rather than a task per frame,
    #: because a streaming decoder's state depends on receiving audio strictly in order.
    caption_frames: asyncio.Queue[CaptionJob] | None = None
    #: Sample index where the current caption segment began, for its `start` timestamp.
    caption_start: int = 0
    caption_drops: int = 0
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
        caption_engine: CaptionEngine | None = None,
        answer_engine: AnswerEngine | None = None,
    ) -> None:
        self.session_id = session_id
        self.settings = settings
        self.transcriber = transcriber
        self.caption_engine = caption_engine
        self.answer_engine = answer_engine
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
        #: At most one answer in flight; a new ask cancels its predecessor.
        self._ask: asyncio.Task | None = None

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
            captions=self._new_caption_stream(),
            caption_frames=asyncio.Queue(maxsize=CAPTION_QUEUE_FRAMES),
        )

    def _new_caption_stream(self) -> CaptionStream | None:
        if self.caption_engine is None or not self.caption_engine.loaded:
            return None
        try:
            return self.caption_engine.create_stream()
        except Exception:
            logger.exception("could not start a caption stream; finals only for this source")
            return None

    # ------------------------------------------------------------------ lifecycle

    async def start(self) -> None:
        for state in self._sources.values():
            self._tasks.append(
                asyncio.create_task(
                    self._worker(state), name=f"transcribe-{SOURCE_NAMES[state.source]}"
                )
            )
            if state.captions is not None:
                self._tasks.append(
                    asyncio.create_task(
                        self._caption_loop(state), name=f"captions-{SOURCE_NAMES[state.source]}"
                    )
                )
        self._tasks.append(asyncio.create_task(self._watchdog(), name="idle-watchdog"))

    async def close(self, drain_timeout: float = 20.0) -> None:
        """Flush pending audio, let the queued utterances finish, then stop."""
        self._closing = True
        # Before the drain loop, not after: a provider that has stopped sending would
        # otherwise hold the socket open for the whole `drain_timeout` while `out.join()`
        # waits on a writer that has nothing left to write.
        if self._ask is not None:
            self._ask.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._ask
            self._ask = None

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

        for state in self._sources.values():
            await self._flush_captions(state)

        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._tasks.clear()

        for state in self._sources.values():
            if state.captions is not None:
                state.captions.close()
                state.captions = None

    async def _flush_captions(self, state: SourceState) -> None:
        """Drain the caption decoder on the way out, so nothing is left mid-decode."""
        if state.captions is None:
            return
        try:
            await state.captions.flush()
        except Exception:
            logger.debug("source %s: caption flush failed", state.source, exc_info=True)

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
        speaking_before = state.segmenter.in_speech
        utterances = state.segmenter.feed(pcm, sample_index)
        self._queue_caption_frame(state, pcm, sample_index, speaking_before)
        for utterance in utterances:
            self._enqueue(state, utterance)
            # Cut the caption line where the utterance was cut, so caption segments and
            # finals describe the same span and the handoff between them is unambiguous.
            self._queue_caption_reset(state)

    def on_flush(self, source: int | None = None) -> None:
        if source is None:
            targets: list[SourceState] = list(self._sources.values())
        else:
            # `.get`, not `[...]`: a client naming a source we never opened would otherwise
            # raise KeyError out of the control handler and take the whole session with it.
            state = self._sources.get(source)
            targets = [state] if state is not None else []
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
        # A fresh decoder rather than reset(): reset() is a soft one that keeps the encoder
        # cache and a couple of decoder tokens from audio that is no longer related.
        if state.captions is not None:
            state.captions.close()
            state.captions = self._new_caption_stream()
        state.caption_start = 0

    def on_ask(self, msg: dict) -> None:
        """ "What should I say?" -- validate and spawn. Synchronous and cheap, like on_audio.

        Every path out of here, including every rejection, ends in exactly one
        ``answer_end``. A client whose "thinking" indicator never clears is the worst
        failure this feature can have, so that is an invariant rather than a nicety.
        """
        ask_id = msg.get("ask_id")
        prompt = msg.get("system_prompt")
        transcript = msg.get("transcript")
        if not isinstance(ask_id, str) or not ask_id:
            # No usable id to answer against: the client filters the stream by ask_id, so an
            # id we invented here would be discarded anyway.
            self.warn("bad_ask", "ask needs a non-empty string ask_id")
            return
        if not isinstance(prompt, str) or not prompt.strip():
            self._reject(ask_id, "bad_ask", "ask needs a non-empty system_prompt")
            return
        if not isinstance(transcript, str) or not transcript.strip():
            self._reject(ask_id, "bad_ask", "ask needs a non-empty transcript")
            return
        if len(prompt) + len(transcript) > self.settings.answer_max_request_chars:
            self._reject(ask_id, "bad_ask", "ask is larger than MS_ANSWER_MAX_REQUEST_CHARS")
            return

        # A second press means "forget that one, try again". The outgoing task reports its
        # own `superseded` end from its CancelledError handler.
        if self._ask is not None and not self._ask.done():
            self._ask.cancel()

        if self.answer_engine is None:
            self._reject(
                ask_id,
                "answer_unavailable",
                "this server has no answer engine configured (set MS_GROQ_API_KEY)",
                reason="unavailable",
            )
            return

        self._ask = asyncio.create_task(
            self._run_ask(ask_id, prompt, transcript), name=f"ask-{ask_id[:8]}"
        )

    # ------------------------------------------------------------------ outbound

    def _send(self, message: dict) -> None:
        try:
            self.out.put_nowait(message)
        except asyncio.QueueFull:
            logger.warning("session %s: outbound queue full, dropping message", self.session_id)

    async def _send_async(self, message: dict) -> None:
        """Send with backpressure instead of dropping.

        ``_send``'s drop-on-full policy is right for captions, which are disposable, and
        survivable for finals. It is wrong for answer deltas: a dropped delta silently
        mangles the middle of text the candidate is about to read out loud. The answer runs
        in its own task, so waiting for queue space is exactly the right thing to do.
        """
        await self.out.put(message)

    def _reject(self, ask_id: str, code: str, message: str, reason: str = "error") -> None:
        """Refuse an ask, told twice: once as a warning, once as the terminal answer_end."""
        self.warn(code, message)
        self._send({"type": "answer_end", "ask_id": ask_id, "reason": reason})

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

    # ------------------------------------------------------------------ captions

    def _queue_caption_frame(
        self, state: SourceState, pcm: memoryview | bytes, sample_index: int, speaking: bool
    ) -> None:
        if state.captions is None or state.caption_frames is None:
            return
        job = CaptionJob(pcm_to_float32(pcm), speaking, sample_index + len(pcm) // 2)
        try:
            state.caption_frames.put_nowait(job)
        except asyncio.QueueFull:
            # The decoder has ~7x headroom at measured RTF, so this means something is badly
            # wrong. Drop rather than grow without bound; captions are disposable.
            state.caption_drops += 1
            if state.caption_drops % 50 == 1:
                logger.warning(
                    "source %s: caption decoder behind, dropped %d frames",
                    state.source,
                    state.caption_drops,
                )

    def _queue_caption_reset(self, state: SourceState) -> None:
        if state.caption_frames is None:
            return
        with contextlib.suppress(asyncio.QueueFull):
            state.caption_frames.put_nowait(CaptionJob(None, False, 0))

    async def _caption_loop(self, state: SourceState) -> None:
        """Feed queued frames into the decoder, in order."""
        assert state.caption_frames is not None
        fed_through = 0
        while True:
            job = await state.caption_frames.get()
            if job.audio is None:
                if state.captions is not None:
                    state.captions.reset()
                # The decoder's new segment starts at the current stream position, not at
                # the utterance's last voiced sample: the cut is only decided one VAD
                # hangover later, and the decoder has already consumed that silence.
                state.caption_start = fed_through
                continue
            fed_through = job.at_sample
            await self._caption_feed(state, job.audio, job.speaking, job.at_sample)

    async def _caption_feed(
        self, state: SourceState, audio: np.ndarray, speaking: bool, start_sample: int
    ) -> None:
        """Push one audio frame into the caption decoder and emit anything new.

        Driven straight off the receive path rather than a polling loop: the streaming model
        emits tokens as audio arrives, so there is nothing to poll for.
        """
        if state.captions is None:
            return
        try:
            update = await state.captions.feed(audio, speaking=speaking)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("source %s: caption decode failed, dropping captions", state.source)
            state.captions = None
            self.warn(
                "captions_failed",
                "live captions stopped; the accurate transcript will continue",
                state.source,
            )
            return
        if update is None or not update.text:
            return

        segment_start = state.caption_start / SAMPLE_RATE
        # `end` is when the last word was *spoken*, from the model's own token timestamps,
        # not when the message happened to be built. That is what makes caption latency
        # measurable rather than tautological.
        if update.last_token_time is not None:
            end = segment_start + update.last_token_time
        else:
            end = start_sample / SAMPLE_RATE

        # No `seq`: the utterance this describes has not been counted yet, so the final
        # counter would be off by one. Captions are keyed by (source, start).
        self._send(
            {
                "type": "partial",
                "source": state.source,
                "text": update.text,
                "committed": update.committed,
                "start": round(segment_start, 3),
                "end": round(end, 3),
            }
        )

    # ------------------------------------------------------------------ answers

    async def _run_ask(self, ask_id: str, system_prompt: str, transcript: str) -> None:
        """Stream one answer, and end it exactly once whatever happens."""
        engine = self.answer_engine
        assert engine is not None  # on_ask refuses the ask when there is no engine
        flush_every = self.settings.answer_delta_flush_ms / 1000
        buffer: list[str] = []
        last_flush = time.monotonic()

        async def flush() -> None:
            nonlocal last_flush
            if not buffer:
                return
            text = "".join(buffer)
            buffer.clear()
            last_flush = time.monotonic()
            await self._send_async({"type": "answer_delta", "ask_id": ask_id, "text": text})

        await self._send_async(
            {
                "type": "answer_start",
                "ask_id": ask_id,
                "model": getattr(engine, "model", None) or engine.description,
            }
        )

        # Composed here rather than inside the engine: the output contract is policy, not
        # transport, so every engine gets it -- and a test can see the prompt that was
        # actually sent instead of taking the guardrail on faith.
        prompt = compose_system_prompt(system_prompt)

        reason = "stop"
        outcome: dict = {}
        produced = 0
        try:
            async with asyncio.timeout(self.settings.answer_total_timeout_s):
                async for piece in engine.stream(
                    system_prompt=prompt, transcript=transcript, outcome=outcome
                ):
                    produced += len(piece)
                    buffer.append(piece)
                    # Coalesce: the provider emits a chunk per token, and one frame each
                    # would swamp the outbound queue. Break early on a newline so the
                    # client can commit whole lines to scrollback as they finish.
                    if "\n" in piece or time.monotonic() - last_flush >= flush_every:
                        await flush()
            await flush()
            # The provider's own verdict, so a truncated answer does not look complete.
            reason = outcome.get("finish_reason") or "stop"
            if not produced:
                # A stream that ends having said nothing is the hardest failure to diagnose
                # from the outside: the candidate sees "thinking..." and then nothing at all.
                # Name it, and say the thing that actually fixes it.
                reason = "empty"
                logger.warning(
                    "session %s: answer %s produced no text (finish_reason=%s)",
                    self.session_id,
                    ask_id,
                    outcome.get("finish_reason"),
                )
                self.warn(
                    "answer_empty",
                    "the model returned no answer text. A reasoning model can spend a whole "
                    "answer thinking: set MS_ANSWER_REASONING_EFFORT=low, clear or raise "
                    "MS_ANSWER_MAX_TOKENS if you have set one, or pick a different "
                    "MS_ANSWER_MODEL.",
                )
        except asyncio.CancelledError:
            # A newer ask (or shutdown) took over. `_send`, not `_send_async`: awaiting
            # anything while cancelled would just raise again, and put_nowait cannot block.
            self._send({"type": "answer_end", "ask_id": ask_id, "reason": "superseded"})
            raise
        except TimeoutError:
            # Keep whatever already arrived: half an answer still beats none.
            await flush()
            reason = "timeout"
            logger.warning("session %s: answer %s timed out", self.session_id, ask_id)
        except AnswerError as exc:
            await flush()
            reason = "stalled" if exc.code == "answer_stalled" else "error"
            self._send({"type": "error", "code": exc.code, "message": str(exc)})
        except Exception:
            await flush()
            reason = "error"
            logger.exception("session %s: answer %s failed", self.session_id, ask_id)
            self._send(
                {
                    "type": "error",
                    "code": "answer_failed",
                    "message": "generating an answer failed",
                }
            )
        await self._send_async({"type": "answer_end", "ask_id": ask_id, "reason": reason})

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
