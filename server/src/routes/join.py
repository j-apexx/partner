"""Joining a shared session: ``/v1/join`` for a guest's socket, ``/v1/rooms/{id}`` to look first.

A guest joins a session by the id its host's client shows, and has to be signed in: the session
is somebody's interview, and its host is shown who is watching it. See ``rooms.py`` for what a
guest sees and what it can do.

The socket carries JSON only -- a guest sends no audio -- and opens with a ``join`` message
holding the session id and the guest's token, as the stream's hello holds them, and for the same
reason: a browser-grade WebSocket cannot set headers, and a token in a URL ends up in logs.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging

from fastapi import APIRouter, Request, WebSocket

from auth import AccountDep, error
from rooms import Guest, Room, RoomEnded, RoomFull
from routes.stream import _DISCONNECTS, BadToken, _close_with_error, account_for

logger = logging.getLogger(__name__)

router = APIRouter()

JOIN_TIMEOUT = 10.0


@router.get("/v1/rooms/{session_id}")
async def get_room(session_id: str, request: Request, account: AccountDep) -> dict:
    """Whether a session can be joined, and whose it is -- asked before opening a window for it.

    Any signed-in account may ask, as any may join: knowing the id is what grants it, the same
    way knowing a meeting link does.
    """
    room: Room | None = request.app.state.rooms.get(session_id.strip())
    if room is None:
        raise error(404, "unknown_session", "no live session with that id")
    return room.describe()


@router.websocket("/v1/join")
async def join(ws: WebSocket) -> None:
    await ws.accept()
    state = ws.app.state
    try:
        hello = await asyncio.wait_for(ws.receive_json(), timeout=JOIN_TIMEOUT)
    except TimeoutError:
        await _close_with_error(ws, "hello_timeout", "no join frame received")
        return
    except _DISCONNECTS:
        return
    except Exception:
        await _close_with_error(ws, "bad_hello", "first frame must be a JSON join message")
        return
    if not isinstance(hello, dict) or hello.get("type") != "join":
        await _close_with_error(ws, "bad_hello", "first frame must be a JSON join message")
        return

    try:
        account = await account_for(state, hello.get("token"))
    except BadToken:
        account = None
    if account is None:
        await _close_with_error(ws, "sign_in_required", "sign in to join a session", status=1008)
        return

    session_id = hello.get("session_id")
    room: Room | None = state.rooms.get(session_id.strip()) if isinstance(session_id, str) else None
    if room is None:
        await _close_with_error(ws, "unknown_session", "no live session with that id", status=1008)
        return
    try:
        guest = room.join(account.id, account.name or account.email)
    except RoomFull:
        await _close_with_error(
            ws, "room_full", "that session has as many guests as it can take", status=1008
        )
        return
    except RoomEnded:
        await _close_with_error(ws, "unknown_session", "that session has ended", status=1008)
        return

    logger.info(
        "account %s joined session %s (client=%s)",
        account.id,
        room.session_id,
        hello.get("client", "unknown"),
    )
    writer = asyncio.create_task(_writer(ws, guest), name=f"guest-{guest.id[:8]}")
    try:
        await _receive_loop(ws, room, guest, writer)
    except _DISCONNECTS:
        pass
    except Exception:
        logger.exception("guest %s of session %s failed", guest.id, room.session_id)
    finally:
        room.leave(guest)
        # Let the writer send what is left -- a goodbye, if the room ended -- then close.
        with contextlib.suppress(asyncio.TimeoutError, TimeoutError, asyncio.CancelledError):
            await asyncio.wait_for(writer, timeout=2.0)
        if not writer.done():
            writer.cancel()
        with contextlib.suppress(Exception):
            await ws.close(code=guest.close_code)


async def _receive_loop(ws: WebSocket, room: Room, guest: Guest, writer: asyncio.Task) -> None:
    """Read the guest's actions until it leaves, or the room lets it go."""
    receive: asyncio.Task | None = None
    try:
        while True:
            receive = asyncio.ensure_future(ws.receive())
            done, _ = await asyncio.wait({receive, writer}, return_when=asyncio.FIRST_COMPLETED)
            if receive not in done:
                # The writer finished: the room ended, or the guest fell behind. Nothing more
                # to read.
                return
            message = receive.result()
            receive = None
            if message.get("type") == "websocket.disconnect":
                return
            text = message.get("text")
            if text is None:
                continue
            try:
                msg = json.loads(text)
            except ValueError:
                continue
            if not isinstance(msg, dict):
                continue
            match msg.get("type"):
                case "bye":
                    return
                case "action":
                    room.guest_action(guest, msg)
                case "chat":
                    room.chat_from_guest(guest, msg.get("text"))
    finally:
        if receive is not None and not receive.done():
            receive.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await receive


async def _writer(ws: WebSocket, guest: Guest) -> None:
    """The only coroutine allowed to send on a guest's socket. Returns on the room's ``None``."""
    while True:
        message = await guest.queue.get()
        if message is None:
            return
        try:
            await ws.send_json(message)
        except _DISCONNECTS:
            return
        except RuntimeError:
            return
