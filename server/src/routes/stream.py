"""The ``/v1/stream`` WebSocket endpoint."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import uuid

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from auth import hash_token
from meeting_protocol import (
    SOURCE_LABELS,
    SOURCE_MIC,
    SOURCE_SPEAKER,
    ProtocolError,
    decode_audio_frame,
)
from rooms import Room
from session import PromptContracts, Session
from store.control import Account, ProfileSnapshot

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

    # Who this meeting belongs to, if the client said. Resolved before the model wait below, so
    # a client with a dead token is told now rather than after a 480 MB download.
    try:
        account = await account_for(state, hello.get("token"))
    except BadToken:
        await _close_with_error(
            ws,
            "bad_token",
            "that token is not valid; sign in again. Omit it entirely to stream without an "
            "account, as the CLI client does.",
            status=1008,
        )
        return
    user_id = account.id if account is not None else None
    profile = await _profile_for(state, user_id, hello.get("profile_id"))
    contracts = await _prompt_set_for(state, account, hello.get("prompt_set_id"))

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
    #: For the `ready` frame below only. The session takes the holder, not this snapshot.
    run = state.llm.current()
    # The model transcribing right now, which the dashboard may have changed since startup.
    # Read once, so the connection's row and its `ready` frame name the same one.
    whisper = state.whisper.active
    # Opened before the session and closed after it, by this route: the recorder outlives
    # `Session.close()` on purpose, because that cancels the session's own tasks before the
    # drain loop has produced the meeting's last finals -- and those are exactly the turns the
    # close-time snapshot exists to save. Never raises; a dead store yields a null recorder.
    recorder = await state.persistence.open_session(
        session_id=session_id,
        sources=sources,
        client=hello.get("client"),
        language=hello.get("language"),
        t0_epoch_ms=hello.get("t0_epoch_ms"),
        user_id=user_id,
        profile=profile,
        whisper_model=whisper.whisper_model,
        whisper_device=whisper.whisper_device,
        whisper_compute_type=whisper.whisper_compute_type,
    )
    session = Session(
        session_id=session_id,
        settings=settings,
        transcriber=state.transcriber,
        caption_engine=state.caption_engine,
        # The holder rather than the engines: the answer configuration can be changed while
        # this meeting is connected, and the session reads it per ask.
        llm=state.llm,
        sources=sources,
        recorder=recorder,
        contracts=contracts,
    )
    await session.start()
    # A session other clients can join by its id (see `rooms.py`): only when the client asks
    # for it, since only a client that can do a guest's actions should be offered them, and
    # only for an account, since a guest has to know whose session it is joining.
    room: Room | None = None
    if hello.get("share") is True and account is not None:
        room = state.rooms.host(
            session_id,
            owner_id=account.id,
            host_name=account.display_name,
            host_key=session,
            send=session.deliver,
        )
    # Loading this meeting's existing turns, if it has any. Off the critical path: a reconnect
    # must not wait for it, and the first ask is bounded separately.
    prime = asyncio.create_task(recorder.prime(), name=f"prime-{session_id[:8]}")
    writer = asyncio.create_task(_writer(ws, session, room), name=f"writer-{session_id[:8]}")

    await ws.send_json(
        {
            "type": "ready",
            "session_id": session_id,
            "model": whisper.whisper_model,
            "device": whisper.whisper_device,
            "compute_type": whisper.whisper_compute_type,
            "language": session.language,
            "partials": state.caption_engine is not None,
            "captions": (
                state.caption_engine.description if state.caption_engine is not None else None
            ),
            # What this connection would answer with *right now*. A later configuration change
            # takes effect on the next ask without a reconnect, so a client that shows these
            # in a status line can be out of date -- which beats either of the alternatives:
            # a reconnect to pick up a setting, or no capability flag at all.
            "answers": (run.answer_engine.description if run.answer_engine is not None else None),
            "answers_quick": (
                run.quick_answer_engine.description if run.quick_answer_engine is not None else None
            ),
            # Whether to send a screenshot with each ask. None tells the client not to capture
            # at all, which is also the answer when there is no answer engine to use one.
            "screen": (
                run.screen_engine.description
                if run.screen_engine is not None and run.answer_engine is not None
                else None
            ),
            # Which end is the authority on the transcript for this connection. A capability
            # flag rather than something the client can infer: from the outside, "the server
            # kept nothing" and "the server kept it and will use it" look identical, and
            # guessing wrong in either direction fails an interview rather than a request.
            "transcript_owner": "server" if recorder.owns_transcript else "client",
            # Whether other clients can join this session by its id. Absent when it cannot.
            **({"share": True} if room is not None else {}),
        }
    )
    if room is not None:
        room.host_ready(session)
    logger.info(
        "session %s started (sources=%s, client=%s, account=%s)",
        session_id,
        [SOURCE_LABELS[s] for s in sources],
        hello.get("client", "unknown"),
        user_id or "anonymous",
    )

    close_reason = "disconnected"
    try:
        close_reason = await _receive_loop(ws, session, room)
    except _DISCONNECTS:
        logger.info("session %s disconnected", session_id)
    except Exception:
        close_reason = "error"
        logger.exception("session %s failed", session_id)
    finally:
        # Flush and drain before killing the writer, so the last sentence still gets sent.
        await session.close()
        with contextlib.suppress(asyncio.TimeoutError, TimeoutError):
            await asyncio.wait_for(session.out.join(), timeout=5.0)
        # After session.close(), so the meeting's last finals exist to be snapshotted, and
        # before the socket goes: this is the only place that records how it ended.
        prime.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await prime
        with contextlib.suppress(Exception):
            await recorder.close(close_reason, audio=session.audio_summary())
        writer.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await writer
        # After the writer, so the meeting's last finals have reached the guests too. A goodbye
        # ends the shared session; anything else waits for the host to reconnect.
        if room is not None:
            room.detach(session, said_bye=close_reason == "bye")
        # Starlette does not close the socket when the handler returns, so say goodbye
        # explicitly; otherwise a client that keeps reading waits forever.
        with contextlib.suppress(Exception):
            await ws.close()
        logger.info("session %s closed", session_id)


class BadToken(Exception):
    """The hello carried a token this server does not recognise."""


async def account_for(state, token: object) -> Account | None:
    """Whose meeting this is, from the hello's optional token.

    ``None`` for a stream that sent no token -- the anonymous case, which is every ``client_cli``
    session and stays supported.

    A token the store **rejects** raises, and the socket closes. Treating a dead token as
    anonymous would leave a client that believed it was signed in looking at an empty session
    list with nothing to explain it, and the fix -- sign in again -- is one the user has to be
    told about.

    A token the store cannot **check** does not raise: a missing or unreachable control plane
    degrades to anonymous, with a log line. Transcription is entirely local, and refusing a
    session over a database hiccup would stop a live interview for something it does not need --
    the same "degrade rather than fail" call the persistence layer makes everywhere else. It
    costs nothing that is recoverable, either: with Postgres down there is no meeting row to
    attribute, and an existing meeting keeps the owner it was opened with, because adoption only
    ever fills a ``user_id`` that is NULL.
    """
    if token is None:
        return None
    if not isinstance(token, str) or not token.strip():
        # Present and unusable is a client bug, not a server condition, and it is the one shape
        # of this that is worth reporting rather than ignoring.
        raise BadToken
    control = state.control
    if not control.available:
        logger.warning(
            "a stream sent a token but this server has no usable control plane (%s), so the "
            "meeting is recorded against no account",
            control.unavailable_reason,
        )
        return None
    try:
        account = await control.account_for_token(hash_token(token.strip()))
    except Exception:
        logger.exception("could not resolve the token on a stream hello; continuing anonymously")
        return None
    if account is None:
        raise BadToken
    return account


async def _profile_for(state, user_id: uuid.UUID | None, raw: object) -> ProfileSnapshot | None:
    """The profile the hello named, if it is one of this account's. Otherwise ``None``.

    Never closes the socket: the profile is a label on the record, and the prompt itself
    travels with every ask anyway, so a profile that was deleted a moment ago, or a store that
    is down, must not cost a live interview. It is logged and the meeting is recorded without
    one.
    """
    if raw is None or user_id is None:
        return None
    try:
        profile_id = uuid.UUID(str(raw))
    except ValueError:
        logger.warning("a stream hello named a profile_id that is not a uuid: %r", raw)
        return None
    control = state.control
    if not control.available:
        return None
    try:
        row = await control.get_profile(profile_id, owner_id=user_id)
    except Exception:
        logger.exception("could not read profile %s; recording the meeting without it", raw)
        return None
    if row is None:
        logger.warning("a stream hello named profile %s, which its account does not have", raw)
        return None
    return ProfileSnapshot(id=row.id, title=row.title, content=row.content)


async def _prompt_set_for(state, account: Account | None, raw: object) -> PromptContracts | None:
    """The contracts of the prompt set the hello named, or ``None`` for the server's own.

    Only for an account whose plan has prompt sets (Pro or Max), and only its own set. Read
    once, here: an edit to the set applies from the next session. Like the profile, never
    closes the socket -- a set that is gone, a plan that no longer has them, or a store that is
    down all fall back to the server's contracts, which is what a Free account gets anyway.
    """
    if raw is None or account is None:
        return None
    if not account.has_prompt_sets:
        logger.info(
            "%s named a prompt set on the %s plan; answering with the server's prompts",
            account.email,
            account.plan,
        )
        return None
    try:
        prompt_set_id = uuid.UUID(str(raw))
    except ValueError:
        logger.warning("a stream hello named a prompt_set_id that is not a uuid: %r", raw)
        return None
    control = state.control
    if not control.available:
        return None
    try:
        row = await control.get_prompt_set(prompt_set_id, owner_id=account.id)
    except Exception:
        logger.exception("could not read prompt set %s; using the server's prompts", raw)
        return None
    if row is None:
        logger.warning("a stream hello named prompt set %s, which its account does not have", raw)
        return None
    return PromptContracts(answer=row.answer_contract, quick=row.quick_contract)


async def _receive_loop(ws: WebSocket, session: Session, room: Room | None = None) -> str:
    """Read frames until the client goes away, and say how it went.

    Uses the raw ASGI message rather than ``receive_bytes``/``receive_json``: those assume
    which kind of frame arrived and raise ``KeyError`` when the client interleaves a text
    control frame into the binary audio stream, which this protocol explicitly allows.

    Returns the close reason, recorded against the connection: ``bye`` for a client that said
    goodbye, ``disconnected`` for one that just went away. The difference is worth keeping --
    a meeting full of `disconnected` connections is a flaky network, not a tidy exit.
    """
    while True:
        message = await ws.receive()
        kind = message.get("type")
        if kind == "websocket.disconnect":
            return "disconnected"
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
        if not await _handle_control(ws, session, text, room):
            return "bye"


async def _handle_control(
    ws: WebSocket, session: Session, text: str, room: Room | None = None
) -> bool:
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
            if room is not None:
                # First, so the guests have the answer open before its first delta.
                room.on_host_ask(session, msg)
            session.on_ask(msg)
        case "screen":
            # The screenshot for an ask that said one was coming. Sync, like the ask: it only
            # hands the image to the task already waiting for it.
            session.on_screen(msg)
        case "share_state":
            # The host's text size and capture queue, shown to its guests as they are.
            if room is not None:
                room.on_host_state(session, msg.get("state"))
        case "chat":
            # A chat message to this session's guests. Nothing to send it to when unshared.
            if room is not None:
                room.chat_from_host(session, msg.get("text"))
        case "hello":
            # Re-hello on a live socket: still nothing to do, but no longer a pure no-op
            # decision. The session_id now selects which meeting's transcript this connection
            # appends to, so honouring a change would re-key a session mid-flight and splice
            # two interviews together. Ignoring it is the safe answer; saying so is the point.
            if (
                isinstance(sent := msg.get("session_id"), str)
                and sent
                and sent != session.session_id
            ):
                logger.warning(
                    "session %s: ignoring a repeat hello for a different session_id (%s). "
                    "The transcript stays with the id this socket opened with.",
                    session.session_id,
                    sent,
                )
        case other:
            session.warn("unknown_control", f"ignoring control message {other!r}")
    return True


async def _writer(ws: WebSocket, session: Session, room: Room | None = None) -> None:
    """The only coroutine allowed to send on this socket."""
    while True:
        message = await session.out.get()
        if room is not None:
            # A copy for the guests, of the parts they see. Before the send, so a slow host
            # does not hold them up.
            room.from_host(session, message)
        try:
            await ws.send_json(message)
        except _DISCONNECTS:
            return
        except RuntimeError:
            return  # socket already closed
        finally:
            session.out.task_done()


async def _close_with_error(ws: WebSocket, code: str, message: str, *, status: int = 1002) -> None:
    """Say what was wrong in this protocol's own ``{code, message}`` shape, then close.

    ``status`` is the WebSocket close code: 1002 (protocol error) for a malformed hello, 1008
    (policy violation) for one that was well-formed and refused. The error frame is what a
    client actually displays; the close code is for everything in between.
    """
    with contextlib.suppress(Exception):
        await ws.send_json({"type": "error", "code": code, "message": message})
        await ws.close(code=status)
