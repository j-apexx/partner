"""The ``/v1/stream`` WebSocket endpoint."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import uuid

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from meeting_protocol import (
    SOURCE_LABELS,
    SOURCE_MIC,
    SOURCE_SPEAKER,
    ProtocolError,
    decode_audio_frame,
)
from session import Session

logger = logging.getLogger(__name__)

router = APIRouter()

HELLO_TIMEOUT = 10.0
LOADING_PING_INTERVAL = 2.0

# Starlette raises WebSocketDisconnect on a clean client close, but newer versions can also
# raise this when the application reads after the transport is gone.
_DISCONNECTS: tuple[type[BaseException], ...] = (WebSocketDisconnect,)
try:  # pragma: no cover - depends on the installed Starlette
    from starlette.websockets import WebSocketDisconnected  # type: ignore[attr-defined]

    _DISCONNECTS = (WebSocketDisconnect, WebSocketDisconnected)
except ImportError:
    pass


@router.websocket("/v1/stream")
async def stream(ws: WebSocket) -> None:
    await ws.accept()
    state = ws.app.state
    try:
        hello = await asyncio.wait_for(ws.receive_json(), timeout=HELLO_TIMEOUT)
    except TimeoutError:
        await _close_with_error(ws, "hello_timeout", "no hello frame received")
        return
    except _DISCONNECTS:
        return
    except Exception:
        await _close_with_error(ws, "bad_hello", "first frame must be a JSON hello message")
        return

    if not isinstance(hello, dict) or hello.get("type") != "hello":
        await _close_with_error(ws, "bad_hello", "first frame must be a JSON hello message")
        return

    sample_rate = hello.get("sample_rate")
    if sample_rate not in (None, 16000):
        await _close_with_error(
            ws, "bad_sample_rate", "audio must be 16000 Hz mono int16; resample on the client"
        )
        return

    sources = [
        s for s in hello.get("sources") or [SOURCE_MIC, SOURCE_SPEAKER] if s in SOURCE_LABELS
    ]
    if not sources:
        await _close_with_error(ws, "bad_sources", "hello listed no known sources")
        return

    session_id = str(hello.get("session_id") or uuid.uuid4())

    # Wait for the model rather than failing: the first run of a fresh install downloads
    # several hundred MB, and the client shows this as a status line.
    if not state.ready.is_set():
        try:
            while True:
                await ws.send_json(
                    {
                        "type": "loading",
                        "message": f"server is loading {state.transcriber.description}",
                    }
                )
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(state.ready.wait(), timeout=LOADING_PING_INTERVAL)
                if state.ready.is_set():
                    break
        except _DISCONNECTS:
            return

    settings = state.settings
    session = Session(
        session_id=session_id,
        settings=settings,
        transcriber=state.transcriber,
        caption_engine=state.caption_engine,
        answer_engine=state.answer_engine,
        quick_answer_engine=state.quick_answer_engine,
        sources=sources,
    )
    await session.start()
    writer = asyncio.create_task(_writer(ws, session), name=f"writer-{session_id[:8]}")

    await ws.send_json(
        {
            "type": "ready",
            "session_id": session_id,
            "model": settings.whisper_model,
            "device": settings.whisper_device,
            "compute_type": settings.whisper_compute_type,
            "language": session.language,
            "partials": state.caption_engine is not None,
            "captions": (
                state.caption_engine.description if state.caption_engine is not None else None
            ),
            "answers": (
                state.answer_engine.description if state.answer_engine is not None else None
            ),
            "answers_quick": (
                state.quick_answer_engine.description
                if state.quick_answer_engine is not None
                else None
            ),
        }
    )
    logger.info(
        "session %s started (sources=%s, client=%s)",
        session_id,
        [SOURCE_LABELS[s] for s in sources],
        hello.get("client", "unknown"),
    )

    try:
        await _receive_loop(ws, session)
    except _DISCONNECTS:
        logger.info("session %s disconnected", session_id)
    except Exception:
        logger.exception("session %s failed", session_id)
    finally:
        # Flush and drain before killing the writer, so the last sentence still gets sent.
        await session.close()
        with contextlib.suppress(asyncio.TimeoutError, TimeoutError):
            await asyncio.wait_for(session.out.join(), timeout=5.0)
        writer.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await writer
        # Starlette does not close the socket when the handler returns, so say goodbye
        # explicitly; otherwise a client that keeps reading waits forever.
        with contextlib.suppress(Exception):
            await ws.close()
        logger.info("session %s closed", session_id)


async def _receive_loop(ws: WebSocket, session: Session) -> None:
    """Read frames until the client goes away.

    Uses the raw ASGI message rather than ``receive_bytes``/``receive_json``: those assume
    which kind of frame arrived and raise ``KeyError`` when the client interleaves a text
    control frame into the binary audio stream, which this protocol explicitly allows.
    """
    while True:
        message = await ws.receive()
        kind = message.get("type")
        if kind == "websocket.disconnect":
            return
        if kind != "websocket.receive":
            continue

        data = message.get("bytes")
        if data is not None:
            try:
                frame = decode_audio_frame(data)
            except ProtocolError as exc:
                session.warn("bad_frame", str(exc))
                continue
            session.on_audio(frame.source, frame.sample_index, frame.pcm)
            continue

        text = message.get("text")
        if text is None:
            continue
        if not await _handle_control(ws, session, text):
            return


async def _handle_control(ws: WebSocket, session: Session, text: str) -> bool:
    """Returns False when the client said goodbye."""
    try:
        msg = json.loads(text)
    except ValueError:
        session.warn("bad_control", "control frame was not valid JSON")
        return True
    if not isinstance(msg, dict):
        return True

    match msg.get("type"):
        case "bye":
            return False
        case "flush":
            session.on_flush(msg.get("source"))
        case "source_restart":
            source = msg.get("source")
            if source in (SOURCE_MIC, SOURCE_SPEAKER):
                logger.info(
                    "session %s: source %s restarted (%s)",
                    session.session_id,
                    SOURCE_LABELS[source],
                    msg.get("reason", "unspecified"),
                )
                session.on_source_restart(source)
        case "ask":
            # Sync, and it only spawns a task: a 12 KB ask must not stall the audio receive
            # loop. Validation lives in on_ask, which is the single place that guarantees
            # every ask ends with an answer_end.
            session.on_ask(msg)
        case "hello":
            pass  # re-hello after a reconnect on the same socket: nothing to do
        case other:
            session.warn("unknown_control", f"ignoring control message {other!r}")
    return True


async def _writer(ws: WebSocket, session: Session) -> None:
    """The only coroutine allowed to send on this socket."""
    while True:
        message = await session.out.get()
        try:
            await ws.send_json(message)
        except _DISCONNECTS:
            return
        except RuntimeError:
            return  # socket already closed
        finally:
            session.out.task_done()


async def _close_with_error(ws: WebSocket, code: str, message: str) -> None:
    with contextlib.suppress(Exception):
        await ws.send_json({"type": "error", "code": code, "message": message})
        await ws.close(code=1002)
