"""Client orchestration: capture threads -> one WebSocket -> renderer.

Shape:

* one OS thread per audio source, because host audio APIs are blocking;
* a single bounded sink both threads push into, so an outage drops stale audio instead of
  growing without limit;
* one WebSocket carrying both sources, with a sender task and a receiver task;
* the capture threads outlive reconnects -- devices stay open, only the socket is rebuilt.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import random
import threading
import time
import uuid
import wave
from collections import deque
from dataclasses import dataclass
from pathlib import Path

from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

from audio import AudioSourceError, DeviceChanged, make_source
from config import (
    ASK_CONTEXT_CHARS,
    ASK_CONTEXT_TURNS,
    ASK_PARTIAL_TTL_S,
    ClientConfig,
    SessionStats,
)
from meeting_protocol import (
    SAMPLE_INDEX_MODULUS,
    SAMPLE_RATE,
    SOURCE_NAMES,
    encode_audio_frame,
)
from render import Renderer
from transcript import TranscriptBuffer

logger = logging.getLogger(__name__)

_TICK_INTERVAL = 0.25
_FAREWELL_TIMEOUT = 60.0
#: Repeat shutdown signals inside this window count as one Ctrl-C.
_ABORT_DEBOUNCE = 1.5
#: A second keypress inside this window is a fat finger, not a request to start over. Without
#: it a double-tap cancels a perfectly good answer a fifth of a second in.
_ASK_DEBOUNCE = 0.75


# ---------------------------------------------------------------- sink items


@dataclass(slots=True)
class AudioItem:
    source: int
    sample_index: int
    pcm: bytes


@dataclass(slots=True)
class ControlItem:
    message: dict


@dataclass(slots=True)
class NoticeItem:
    level: str  # status | warning | error
    text: str


@dataclass(slots=True)
class SourceDone:
    source: int


Item = AudioItem | ControlItem | NoticeItem | SourceDone


class FrameSink:
    """Bounded hand-off from the capture threads to the event loop.

    ``deque`` with a ``maxlen`` is exactly the right structure here: appends and pops from
    opposite ends are atomic, and overflow silently discards the oldest frame, which is the
    policy we want for live audio.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop, maxlen: int) -> None:
        self._items: deque[Item] = deque(maxlen=maxlen)
        self._event = asyncio.Event()
        self._loop = loop
        self.dropped = 0

    def push(self, item: Item) -> None:
        if len(self._items) == self._items.maxlen:
            self.dropped += 1
        self._items.append(item)
        self._loop.call_soon_threadsafe(self._event.set)

    def push_front(self, item: Item) -> None:
        """Jump the audio queue.

        Needed, not cosmetic: ``get`` pops from the left and overflow discards the left, so a
        control message appended normally waits behind up to ``buffer_ms`` of audio and is the
        first thing thrown away during an outage. Pushing to the front evicts the newest audio
        frame instead, which for a keypress the user is waiting on is the right trade.
        """
        self._items.appendleft(item)
        self._loop.call_soon_threadsafe(self._event.set)

    async def get(self) -> Item:
        while True:
            if self._items:
                return self._items.popleft()
            self._event.clear()
            # Re-check after clearing: a push between the check and the clear would
            # otherwise leave us waiting on an event nobody will set again.
            if self._items:
                continue
            await self._event.wait()


# ---------------------------------------------------------------- capture


class CaptureWorker(threading.Thread):
    def __init__(
        self,
        source_obj,
        sink: FrameSink,
        stop: threading.Event,
        *,
        tail_ms: int,
        record_path: Path | None = None,
    ) -> None:
        super().__init__(name=f"capture-{SOURCE_NAMES.get(source_obj.source, '?')}", daemon=True)
        self.source = source_obj.source
        self._src = source_obj
        self._sink = sink
        # `_stop` is taken by threading.Thread itself.
        self._stop_event = stop
        self._tail_ms = tail_ms
        self._record_path = record_path
        self._recorder: wave.Wave_write | None = None

    def run(self) -> None:
        if self._record_path is not None:
            self._recorder = wave.open(str(self._record_path), "wb")
            self._recorder.setnchannels(1)
            self._recorder.setsampwidth(2)
            self._recorder.setframerate(SAMPLE_RATE)
        try:
            self._run()
        except Exception as exc:
            # Backends are thin wrappers over host audio APIs and can raise things the
            # typed AudioSourceError hierarchy does not cover. Report it through the
            # renderer and retire this source; never let the thread die with a traceback
            # and leave the user staring at a client that produces nothing.
            logger.exception("capture thread for source %s failed", self.source)
            self._sink.push(NoticeItem("error", f"{self._src.name}: capture stopped: {exc}"))
            self._sink.push(SourceDone(self.source))
        finally:
            with contextlib.suppress(Exception):
                self._src.close()
            if self._recorder is not None:
                with contextlib.suppress(Exception):
                    self._recorder.close()

    def _run(self) -> None:
        sample_index = 0
        opened = False
        first_open = True
        backoff = 0.5
        tail_ms = 0.0
        frame_ms_estimate = 0.0

        while not self._stop_event.is_set():
            if not opened:
                try:
                    self._src.open()
                except AudioSourceError as exc:
                    if first_open:
                        # Nothing we can do: report once and let the other source carry on.
                        self._sink.push(NoticeItem("error", str(exc)))
                        self._sink.push(SourceDone(self._src.source))
                        return
                    self._sink.push(NoticeItem("warning", f"reopen failed: {exc}"))
                    if backoff > 8:
                        self._sink.push(SourceDone(self._src.source))
                        return
                    time.sleep(backoff)
                    backoff = min(backoff * 2, 10)
                    continue
                opened = True
                backoff = 0.5
                sample_index = 0
                if first_open:
                    self._sink.push(NoticeItem("status", f"capturing {self._src.name}"))
                    first_open = False
                else:
                    # Sample indices restart from zero; tell the server so it does not read
                    # the jump as a gap.
                    self._sink.push(
                        ControlItem(
                            {
                                "type": "source_restart",
                                "source": self._src.source,
                                "reason": "device reopened",
                            }
                        )
                    )

            try:
                pcm = self._src.read()
            except DeviceChanged as exc:
                self._sink.push(NoticeItem("warning", str(exc)))
                with contextlib.suppress(Exception):
                    self._src.close()
                opened = False
                time.sleep(0.3)
                continue
            except AudioSourceError as exc:
                self._sink.push(NoticeItem("warning", f"capture error: {exc}"))
                with contextlib.suppress(Exception):
                    self._src.close()
                opened = False
                time.sleep(backoff)
                backoff = min(backoff * 2, 10)
                continue

            if pcm:
                if self._recorder is not None:
                    self._recorder.writeframes(pcm)
                self._sink.push(
                    AudioItem(self._src.source, sample_index % SAMPLE_INDEX_MODULUS, pcm)
                )
                frame_ms_estimate = len(pcm) / 2 / SAMPLE_RATE * 1000
                sample_index += len(pcm) // 2

            # A finite source (WAV replay) keeps emitting silence once it runs dry; send a
            # little of it so the server closes the last utterance, then finish.
            if getattr(self._src, "exhausted", False):
                tail_ms += frame_ms_estimate or 20.0
                if tail_ms >= self._tail_ms:
                    self._sink.push(SourceDone(self._src.source))
                    return


# ---------------------------------------------------------------- the client


class TranscriptionClient:
    def __init__(self, config: ClientConfig, renderer: Renderer) -> None:
        self.config = config
        self.renderer = renderer
        self.stats = SessionStats()
        #: Minted once per process and re-sent on every reconnect, which is what lets a server
        #: with a store treat all of this process's connections as one meeting.
        self.session_id = str(uuid.uuid4())
        # The interview. Still accumulated here even when the server keeps its own, because
        # this buffer has three jobs and only one of them has moved: it is the model for what
        # is on screen, it answers "has anything been said yet?" on the hotkey, and it is the
        # fallback for an older server or one whose store is unreachable.
        self.transcript = TranscriptBuffer(
            max_chars=ASK_CONTEXT_CHARS,
            max_turns=ASK_CONTEXT_TURNS,
            partial_ttl_s=ASK_PARTIAL_TTL_S,
        )
        #: Set from `ready`. False until a server says otherwise, which is also what an older
        #: server that never sends the field leaves it as.
        self._server_owns_transcript = False
        self._ask_id: str | None = None
        self._asked_at = 0.0
        self._stop = threading.Event()
        self._finished = asyncio.Event()
        self._abort = asyncio.Event()
        self._active: set[int] = set()
        self._connection = None
        self._shutdown = False
        self._shutdown_requested = False
        self._shutdown_at = 0.0

    async def run(self) -> int:
        cfg = self.config
        loop = asyncio.get_running_loop()
        maxlen = max(8, int(cfg.buffer_ms / cfg.frame_ms) * max(1, len(cfg.sources())))
        self._sink = FrameSink(loop, maxlen)

        workers = self._build_workers()
        if not workers:
            self.renderer.error("no audio sources enabled")
            return 2
        self._active = {w.source for w in workers}
        for worker in workers:
            worker.start()

        ticker = asyncio.create_task(self._ticker(), name="ticker")
        try:
            return await self._connect_loop()
        finally:
            self._stop.set()
            ticker.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await ticker
            for worker in workers:
                worker.join(timeout=1.5)
            if self._sink.dropped:
                self.stats.dropped_frames = self._sink.dropped
                self.renderer.warning(
                    f"dropped {self._sink.dropped} audio frames while disconnected"
                )
            self.renderer.close()

    def _build_workers(self) -> list[CaptureWorker]:
        cfg = self.config
        record_dir = Path(cfg.record_dir) if cfg.record_dir else None
        if record_dir is not None:
            record_dir.mkdir(parents=True, exist_ok=True)

        workers: list[CaptureWorker] = []
        for source in cfg.sources():
            name = SOURCE_NAMES[source]
            try:
                src = make_source(
                    cfg.backend_for(source),
                    source,
                    device=cfg.device_for(source),
                    frame_ms=cfg.frame_ms,
                    wav_path=cfg.wav_for(source),
                    wav_loop=cfg.wav_loop,
                    wav_delay=cfg.mic_delay if name == "mic" else 0.0,
                    wav_gain=cfg.mic_gain if name == "mic" else 1.0,
                )
            except AudioSourceError as exc:
                self.renderer.error(f"{name}: {exc}")
                continue
            workers.append(
                CaptureWorker(
                    src,
                    self._sink,
                    self._stop,
                    tail_ms=cfg.wav_tail_ms,
                    record_path=record_dir / f"{name}.wav" if record_dir else None,
                )
            )
        return workers

    async def _ticker(self) -> None:
        while True:
            await asyncio.sleep(_TICK_INTERVAL)
            self.renderer.tick(time.monotonic())
            # `latency` is updated by the keepalive ping, so it costs nothing to read.
            connection = self._connection
            if connection is not None:
                latency = getattr(connection, "latency", 0.0)
                if latency:
                    self.stats.rtt = latency

    # ------------------------------------------------------------------ connection

    async def _connect_loop(self) -> int:
        backoff = 0.5
        while not self._shutdown:
            try:
                async with connect(
                    self.config.server,
                    # Compressing raw PCM 25 times a second costs CPU on both ends and saves
                    # almost nothing on speech.
                    compression=None,
                    max_queue=64,
                    open_timeout=10,
                    ping_interval=20,
                    ping_timeout=20,
                ) as ws:
                    backoff = 0.5
                    self._connection = ws
                    await self._session(ws)
                    if self._shutdown:
                        return 0
            except (OSError, WebSocketException) as exc:
                if self._shutdown or self._shutdown_requested:
                    # Do not reconnect just to say goodbye: if the user asked to quit while
                    # the server was unreachable, retrying forever leaves them stuck.
                    return 0
                self.stats.reconnects += 1
                self.renderer.warning(f"{exc}; reconnecting in {backoff:.1f}s")
                await asyncio.sleep(backoff + random.uniform(0, 0.3))
                backoff = min(backoff * 2, self.config.reconnect_max_s)
            except asyncio.CancelledError:
                raise
        return 0

    async def _session(self, ws) -> None:
        cfg = self.config
        # A half-streamed answer belonged to a socket that is gone; close it out rather than
        # leaving it frozen on screen. The transcript is deliberately kept -- surviving the
        # reconnect is the point of holding it here.
        if self._ask_id is not None:
            self._ask_id = None
            self.renderer.answer_end("disconnected")
        await ws.send(
            self._json(
                {
                    "type": "hello",
                    "session_id": self.session_id,
                    "sample_rate": SAMPLE_RATE,
                    "sources": cfg.sources(),
                    "language": cfg.language,
                    "t0_epoch_ms": int(time.time() * 1000),
                    "client": "client-cli/0.1.0",
                }
            )
        )
        sender = asyncio.create_task(self._sender(ws), name="sender")
        receiver = asyncio.create_task(self._receiver(ws), name="receiver")
        done, pending = await asyncio.wait({sender, receiver}, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        for task in done:
            exc = task.exception()
            if exc is not None:
                raise exc

    async def _sender(self, ws) -> None:
        while True:
            item = await self._sink.get()
            match item:
                case AudioItem():
                    await ws.send(encode_audio_frame(item.source, item.sample_index, item.pcm))
                case ControlItem():
                    await ws.send(self._json(item.message))
                case NoticeItem():
                    getattr(self.renderer, item.level, self.renderer.status)(item.text)
                case SourceDone():
                    self._active.discard(item.source)
                    if not self._active:
                        await self._farewell(ws)
                        return

    async def _farewell(self, ws) -> None:
        """Ask for the tail of the transcript, then let the server close the socket."""
        self._shutdown = True
        await ws.send(self._json({"type": "flush"}))
        await ws.send(self._json({"type": "bye"}))
        # The queued utterances still take seconds each to transcribe. Wait for them, but
        # stay interruptible.
        done, pending = await asyncio.wait(
            {
                asyncio.create_task(self._finished.wait()),
                asyncio.create_task(self._abort.wait()),
            },
            timeout=_FAREWELL_TIMEOUT,
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def _receiver(self, ws) -> None:
        try:
            async for raw in ws:
                if isinstance(raw, bytes):
                    continue
                try:
                    message = self._loads(raw)
                except ValueError:
                    continue
                self._handle(message)
        finally:
            # Always release _farewell, including on an abrupt close -- otherwise shutdown
            # stalls for the full farewell timeout.
            self._finished.set()

    # ------------------------------------------------------------------ answers

    def request_ask(self) -> None:
        """ "What should I say?" -- called from the hotkey, on the event loop thread."""
        if self._connection is None or self._shutdown_requested:
            self.renderer.error("not connected to the server")
            return
        now = time.monotonic()
        if now - self._asked_at < _ASK_DEBOUNCE:
            return
        transcript = self.transcript.render()
        if not transcript:
            self.renderer.warning("nothing has been transcribed yet")
            return

        self._asked_at = now
        self._ask_id = uuid.uuid4().hex[:12]
        self.stats.asks += 1
        # Opened locally rather than waiting for `answer_start`, so the candidate sees
        # something happen on the keypress instead of after a round trip.
        self.renderer.answer_start(self._ask_id)
        payload: dict = {
            "type": "ask",
            "ask_id": self._ask_id,
            "system_prompt": self.config.system_prompt,
        }
        if not self._server_owns_transcript:
            # Omitted when the server has its own, which saves twelve kilobytes per keypress --
            # and more importantly means the answer is written from the server's transcript,
            # which survived the reconnect this one may not have.
            payload["transcript"] = transcript
        self._sink.push_front(ControlItem(payload))

    def _handle(self, message: dict) -> None:
        match message.get("type"):
            case "final" | "partial":
                # Missing fields would otherwise take down the receive loop and trigger a
                # pointless reconnect; a dropped line is the lesser evil.
                source, text = message.get("source"), message.get("text")
                if not isinstance(source, int) or not isinstance(text, str) or not text:
                    logger.debug("ignoring malformed transcript: %r", message)
                    return
                if message["type"] == "final":
                    self.stats.finals += 1
                    self.transcript.add_final(source, text)
                    self.renderer.final(source, text)
                else:
                    self.stats.partials += 1
                    self.transcript.note_partial(source, text)
                    committed = message.get("committed")
                    self.renderer.partial(
                        source, text, committed if isinstance(committed, str) else ""
                    )
            case "answer_start":
                pass  # already opened locally by request_ask
            case "answer_delta":
                # Filtered by ask_id: a superseded answer's deltas can still be in flight,
                # and appending them to the new one would interleave two answers.
                text = message.get("text")
                if message.get("ask_id") == self._ask_id and isinstance(text, str):
                    # Absent (or malformed) means the answer proper, which is what a
                    # single-stage server sends.
                    stage = message.get("stage")
                    self.renderer.answer_delta(text, stage if isinstance(stage, str) else "primary")
            case "answer_end":
                if message.get("ask_id") == self._ask_id:
                    self._ask_id = None
                    reason = message.get("reason")
                    self.renderer.answer_end(
                        reason if isinstance(reason, str) else "stop",
                        # Absent from a single-stage server, an older one, and any ask where
                        # the answer proper actually ran. `is True`, like every other field
                        # validated in here.
                        quick_only=message.get("quick_only") is True,
                    )
            case "ready":
                language = message.get("language") or "auto"
                captions = message.get("captions") or "off"
                answers = message.get("answers") or "off"
                # The pre-answer engine too: a misconfigured bridge is worth seeing at
                # connect time rather than at the moment it was supposed to buy two seconds.
                quick = message.get("answers_quick") or "off"
                # Learned per connection, not once per process: a reconnect may land on a
                # differently configured server, or on the same one with its store now down.
                self._server_owns_transcript = message.get("transcript_owner") == "server"
                transcript_owner = "server" if self._server_owns_transcript else "client"
                self.renderer.status(
                    f"connected: {message.get('model')} on {message.get('device')}"
                    f" ({message.get('compute_type')}), language={language}"
                    f", captions={captions}, answers={answers}, quick={quick}"
                    f", transcript={transcript_owner}"
                )
            case "loading":
                self.renderer.status(message.get("message", "server is loading the model"))
            case "warning":
                self.renderer.warning(message.get("message", ""))
            case "error":
                self.renderer.error(message.get("message", ""))

    @staticmethod
    def _json(payload: dict) -> str:
        return json.dumps(payload)

    @staticmethod
    def _loads(raw: str) -> dict:
        value = json.loads(raw)
        if not isinstance(value, dict):
            raise ValueError("expected a JSON object")
        return value

    def request_shutdown(self) -> None:
        """Ctrl-C: stop capturing, but let the already-queued transcripts arrive.

        Pressing it again gives up on the transcripts still in the model.
        """
        now = time.monotonic()
        if self._shutdown_requested:
            # One Ctrl-C can arrive more than once -- the terminal signals the whole
            # foreground process group, and a launcher like `uv run` forwards it as well.
            # Without this window, a single press would take the force-quit path.
            if now - self._shutdown_at < _ABORT_DEBOUNCE:
                return
            self.renderer.status("quitting without waiting for the remaining transcripts")
            self._abort.set()
            return
        self._shutdown_requested = True
        self._shutdown_at = now
        self._stop.set()
        self.renderer.status("finishing up -- press Ctrl-C again to quit immediately")
        # Waking the sender through the sink keeps the shutdown path identical to the one a
        # finite (WAV) source takes: flush, bye, drain.
        for source in list(self._active):
            self._sink.push(SourceDone(source))
