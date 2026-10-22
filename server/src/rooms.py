"""Shared sessions: one client hosts a meeting, and others join it by its session id.

The host is the desktop client that is streaming the meeting's audio, on ``/v1/stream``. A guest
is another signed-in client, on ``/v1/join``, that sees what the host sees -- the live captions
and every answer, as they are written -- and can do what the host can: ask, answer from the
screen, capture the screen, make the answers' text larger or smaller, hide the host's windows
from screen sharing -- and chat with the host and each other.

**The host does the guest's actions; this module only relays them.** An ask is answered from the
host's transcript, with the host's profile, and a screen ask reads the host's screen -- so a
guest's ask is sent to the host as a ``guest_action``, and the host's client asks exactly as if
its own button had been pressed. What comes back flows to everyone the same way the host's own
answers do. That keeps one answer path rather than two, and it means a guest can never do
anything the host's client would not.

**What a guest sees is a copy of what the host's client sees,** filtered the same way the host's
client filters it: an answer's deltas count only while it is the newest ask, and a host that
loses its socket closes its pending answer as ``disconnected``. That is what makes the two
screens match, quirks included, rather than a guest seeing something the host does not.

**Chat is the room's own.** Unlike an action, a chat message is not the host's to do: the room
keeps it and sends it to everyone, its sender included, so every window lists the same messages
in the same order. A host that is offline gets the ones it missed when it comes back
(``chat_history``).

**A late joiner sees the session so far.** The room keeps the finals, the latest live caption
per speaker, the answers, the chat and the host's display state (its text size, its capture
queue), and a guest's first message is that snapshot. Nothing else is replayed, so there is no
race between the snapshot and the live stream: both are built on the event loop, with no
``await`` between taking the snapshot and registering for what follows.

**A room outlives a host reconnect.** The host's client re-sends the same session id after a
dropped socket, and the room re-attaches to the new one; guests are told the host went offline
and came back. A host that says goodbye ends the room; one that never comes back ends it after
``HOST_GRACE_S``.

Rooms are held in memory, like the sessions they mirror. A server restart ends them all, and the
guests' clients say so.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Callable
from dataclasses import dataclass, field

from answers import MAX_QUESTION_CHARS
from meeting_protocol import MAX_CHAT_CHARS

logger = logging.getLogger(__name__)

#: Guests one session may have at once.
MAX_GUESTS = 8
#: Finals kept for a late joiner's caption window: as many as that window keeps.
MAX_FINALS = 500
#: Answers kept for a late joiner. Older ones are not shown to them.
MAX_ANSWERS = 50
#: Messages a guest may fall behind by before it is dropped and has to rejoin. A guest that has
#: missed a delta shows a garbled answer; a fresh snapshot is better than that.
GUEST_QUEUE_SIZE = 2000
#: How long a room waits for a host whose socket dropped without a goodbye.
HOST_GRACE_S = 120.0
#: Chat messages kept for a late joiner, and for a host that comes back.
MAX_CHAT = 200
#: A guest may send ``CHAT_BURST`` messages per ``CHAT_WINDOW_S``. Everything a guest sends the
#: host shares the host's outbound queue with its captions, so a flood must not crowd them out.
CHAT_BURST = 10
CHAT_WINDOW_S = 10.0
#: The sender id of the host's own messages. A guest's id is 12 hex digits, so it never clashes.
HOST_SENDER_ID = "host"

#: What a guest may ask the host to do. The rest of the toolbar -- the caption window, collapsing,
#: ending -- is about the guest's own windows and stays on its side.
#:
#: ``hide_from_sharing`` carries the value wanted (``hidden``) rather than toggling: two people
#: pressing it at once then agree, instead of flipping it back and forth.
GUEST_ACTIONS = frozenset(
    {
        "ask",
        "ask_screen",
        "capture",
        "clear_captures",
        "font_larger",
        "font_smaller",
        "hide_from_sharing",
    }
)
#: The host display state a guest is shown, and nothing else the host might send.
HOST_STATE_INTS = ("font_size", "captures")
HOST_STATE_BOOLS = ("hidden_from_sharing",)

#: WebSocket close codes for a guest the room lets go of.
CLOSE_ENDED = 1000
CLOSE_TOO_SLOW = 1013


class RoomFull(Exception):
    """The room already has ``MAX_GUESTS`` guests."""


class RoomEnded(Exception):
    """The room ended between being looked up and being joined."""


@dataclass(eq=False)
class Guest:
    """One joined client. Everything for it goes through ``queue``; ``None`` closes it."""

    id: str
    account_id: uuid.UUID
    name: str
    queue: asyncio.Queue[dict | None] = field(
        default_factory=lambda: asyncio.Queue(maxsize=GUEST_QUEUE_SIZE)
    )
    #: The close code for the socket once ``None`` is read.
    close_code: int = CLOSE_ENDED
    closed: bool = False
    #: When it sent its latest chat messages, for ``CHAT_BURST``.
    chat_times: deque[float] = field(default_factory=deque)

    def send(self, message: dict) -> None:
        if self.closed:
            return
        try:
            self.queue.put_nowait(message)
        except asyncio.QueueFull:
            logger.warning("guest %s fell too far behind; dropping it so it rejoins", self.id)
            self.close(
                {
                    "type": "error",
                    "code": "too_slow",
                    "message": "this connection fell behind the session; rejoining",
                },
                code=CLOSE_TOO_SLOW,
            )

    def close(self, message: dict | None = None, *, code: int = CLOSE_ENDED) -> None:
        """Send ``message``, if any, and then close. Anything still queued is dropped first when
        the queue is full, so the goodbye always fits."""
        if self.closed:
            return
        self.closed = True
        self.close_code = code
        if self.queue.qsize() + 2 > self.queue.maxsize:
            while not self.queue.empty():
                self.queue.get_nowait()
        if message is not None:
            self.queue.put_nowait(message)
        self.queue.put_nowait(None)

    def describe(self) -> dict:
        return {"id": self.id, "name": self.name}


class Room:
    """One shared session: its host, its guests, and what a late joiner is shown."""

    def __init__(
        self,
        session_id: str,
        owner_id: uuid.UUID,
        host_name: str,
        *,
        on_end: Callable[[Room], None],
    ) -> None:
        self.session_id = session_id
        #: The account that hosts it. Only that account can re-attach as its host.
        self.owner_id = owner_id
        self.host_name = host_name
        self._on_end = on_end
        #: The host's socket (its ``Session``), and how to send to it; ``None`` while offline.
        self._host_key: object | None = None
        self._send_to_host: Callable[[dict], None] | None = None
        self.guests: dict[str, Guest] = {}
        #: Every guest that has ever joined, so an answer asked by one that has since left still
        #: says who asked it.
        self._names: dict[str, str] = {}
        self._finals: deque[dict] = deque(maxlen=MAX_FINALS)
        self._final_count = 0
        self._partials: dict[int, dict] = {}
        self._answers: OrderedDict[str, dict] = OrderedDict()
        #: The newest ask: the only one whose deltas and end are shown, as on the host.
        self._current_ask: str | None = None
        self._chat: deque[dict] = deque(maxlen=MAX_CHAT)
        self.state: dict = {}
        self.ended = False
        self._expiry: asyncio.TimerHandle | None = None

    # ---------------------------------------------------------------- the host

    @property
    def host_online(self) -> bool:
        return self._host_key is not None

    def attach(self, host_key: object, send: Callable[[dict], None]) -> None:
        """A host socket for this session opened. Replaces any earlier one."""
        if self._expiry is not None:
            self._expiry.cancel()
            self._expiry = None
        if self._host_key is not None and self._host_key is not host_key:
            # The old socket is gone even if it has not noticed yet; its client has already
            # closed the answer it was waiting for.
            self._finish_pending("disconnected")
        self._host_key = host_key
        self._send_to_host = send

    def host_ready(self, host_key: object) -> None:
        """The host has its ``ready``: tell it who is here, and tell them it is back."""
        if host_key is not self._host_key:
            return
        self._notify_host()
        # What was said while it was away, or before a restart of its client's socket. The
        # client merges it with what it has, by id.
        if self._chat and self._send_to_host is not None:
            self._send_to_host({"type": "chat_history", "messages": list(self._chat)})
        self._broadcast({"type": "host", "online": True})

    def detach(self, host_key: object, *, said_bye: bool) -> None:
        """A host socket closed. A goodbye ends the room; anything else waits for a reconnect."""
        if host_key is not self._host_key or self.ended:
            return
        self._host_key = None
        self._send_to_host = None
        self._finish_pending("disconnected")
        # Its client's caption window lets them expire; a guest's would show them until then too.
        self._partials.clear()
        if said_bye:
            self.end("ended")
            return
        self._broadcast({"type": "host", "online": False})
        self._expiry = asyncio.get_running_loop().call_later(HOST_GRACE_S, self.end, "host_gone")

    def from_host(self, host_key: object, message: dict) -> None:
        """Something the server sent the host. The parts a guest sees are copied to them."""
        if host_key is not self._host_key or self.ended:
            return
        match message.get("type"):
            case "final":
                self._on_final(message)
            case "partial":
                self._on_partial(message)
            case "answer_delta":
                self._on_delta(message)
            case "answer_end":
                self._on_end_answer(message)

    def on_host_ask(self, host_key: object, msg: dict) -> None:
        """The host asked -- by itself, or for a guest (``asked_by``)."""
        if host_key is not self._host_key or self.ended:
            return
        ask_id = msg.get("ask_id")
        if not isinstance(ask_id, str) or not ask_id:
            return
        question = msg.get("question")
        question = question.strip()[:MAX_QUESTION_CHARS] if isinstance(question, str) else ""
        answer: dict = {
            "ask_id": ask_id,
            "at": int(time.time() * 1000),
            "screen": msg.get("screen") is True,
            "blocks": [],
            "status": "thinking",
        }
        if question:
            answer["question"] = question
        asked_by = msg.get("asked_by")
        if isinstance(asked_by, str) and asked_by in self._names:
            answer["asked_by"] = {"id": asked_by, "name": self._names[asked_by]}
        self._answers.pop(ask_id, None)
        self._answers[ask_id] = answer
        while len(self._answers) > MAX_ANSWERS:
            self._answers.popitem(last=False)
        self._current_ask = ask_id
        self._broadcast(
            {
                "type": "answer_open",
                **{k: v for k, v in answer.items() if k not in ("blocks", "status")},
            }
        )

    def on_host_state(self, host_key: object, state: object) -> None:
        """The host's display state changed: its text size, its capture queue, and whether its
        windows are hidden from screen sharing."""
        if host_key is not self._host_key or self.ended or not isinstance(state, dict):
            return
        cleaned = {
            key: value
            for key in HOST_STATE_INTS
            if isinstance(value := state.get(key), int) and not isinstance(value, bool)
        }
        cleaned.update(
            {key: value for key in HOST_STATE_BOOLS if isinstance(value := state.get(key), bool)}
        )
        if cleaned == self.state:
            return
        self.state = cleaned
        self._broadcast({"type": "host_state", "state": dict(cleaned)})

    def chat_from_host(self, host_key: object, text: object) -> None:
        """The host sent a chat message."""
        if host_key is not self._host_key or self.ended:
            return
        self._post({"id": HOST_SENDER_ID, "name": self.host_name}, text, host=True)

    def _notify_host(self) -> None:
        if self._send_to_host is not None:
            self._send_to_host(
                {"type": "guests", "guests": [guest.describe() for guest in self.guests.values()]}
            )

    # ---------------------------------------------------------------- what the host is sent

    def _on_final(self, message: dict) -> None:
        source = message.get("source")
        text = message.get("text")
        if not isinstance(text, str):
            return
        self._final_count += 1
        line = {
            "type": "final",
            "source": source,
            "text": text,
            "start": message.get("start"),
            "end": message.get("end"),
            # Counts finals for the room, so a guest that rejoins adds only the ones it lacks.
            "n": self._final_count,
        }
        partial = self._partials.get(source) if isinstance(source, int) else None
        end = message.get("end")
        if (
            partial is not None
            and isinstance(end, int | float)
            and isinstance(partial.get("start"), int | float)
            and partial["start"] < end
        ):
            del self._partials[source]
        if text.strip():
            self._finals.append(line)
        self._broadcast(line)

    def _on_partial(self, message: dict) -> None:
        source = message.get("source")
        text = message.get("text")
        if not isinstance(source, int) or not isinstance(text, str):
            return
        line = {
            "type": "partial",
            "source": source,
            "text": text,
            "start": message.get("start"),
            "end": message.get("end"),
        }
        if text.strip():
            self._partials[source] = line
        else:
            self._partials.pop(source, None)
        self._broadcast(line)

    def _on_delta(self, message: dict) -> None:
        ask_id = message.get("ask_id")
        text = message.get("text")
        if ask_id != self._current_ask or not isinstance(text, str):
            return
        stage = message.get("stage") if message.get("stage") in ("quick", "primary") else "primary"
        answer = self._answers.get(ask_id)
        if answer is not None:
            blocks = answer["blocks"]
            if blocks and blocks[-1]["stage"] == stage:
                blocks[-1]["text"] += text
            else:
                blocks.append({"stage": stage, "text": text})
            answer["status"] = "streaming"
        self._broadcast({"type": "answer_delta", "ask_id": ask_id, "text": text, "stage": stage})

    def _on_end_answer(self, message: dict) -> None:
        ask_id = message.get("ask_id")
        if ask_id != self._current_ask:
            return
        reason = message.get("reason") if isinstance(message.get("reason"), str) else "stop"
        self._end_answer(ask_id, reason, message.get("quick_only") is True)

    def _finish_pending(self, reason: str) -> None:
        if self._current_ask is not None:
            self._end_answer(self._current_ask, reason, False)

    def _end_answer(self, ask_id: str, reason: str, quick_only: bool) -> None:
        self._current_ask = None
        answer = self._answers.get(ask_id)
        if answer is not None:
            answer.update(status="done", reason=reason, quick_only=quick_only)
        end: dict = {"type": "answer_end", "ask_id": ask_id, "reason": reason}
        if quick_only:
            end["quick_only"] = True
        self._broadcast(end)

    # ---------------------------------------------------------------- guests

    def join(self, account_id: uuid.UUID, name: str) -> Guest:
        """Add a guest, its first message the session so far."""
        if self.ended:
            raise RoomEnded
        if len(self.guests) >= MAX_GUESTS:
            raise RoomFull
        guest = Guest(id=uuid.uuid4().hex[:12], account_id=account_id, name=name)
        guest.send(self.snapshot(guest))
        self.guests[guest.id] = guest
        self._names[guest.id] = guest.name
        self._notify_host()
        logger.info("session %s: %s joined", self.session_id, guest.id)
        return guest

    def leave(self, guest: Guest) -> None:
        if self.guests.pop(guest.id, None) is None:
            return
        guest.close()
        self._notify_host()
        logger.info("session %s: %s left", self.session_id, guest.id)

    def guest_action(self, guest: Guest, msg: dict) -> None:
        """A guest pressed something: hand it to the host to do."""
        if guest.id not in self.guests:
            return
        action = msg.get("action")
        if action not in GUEST_ACTIONS:
            guest.send(
                {"type": "warning", "code": "bad_action", "message": f"unknown action {action!r}"}
            )
            return
        hidden = msg.get("hidden")
        if action == "hide_from_sharing" and not isinstance(hidden, bool):
            guest.send(
                {
                    "type": "warning",
                    "code": "bad_action",
                    "message": "hide_from_sharing needs hidden: true or false",
                }
            )
            return
        if self._send_to_host is None:
            guest.send(
                {
                    "type": "warning",
                    "code": "host_offline",
                    "message": "the host is reconnecting; try again in a moment",
                }
            )
            return
        forwarded: dict = {"type": "guest_action", "action": action, "guest": guest.describe()}
        question = msg.get("question")
        if action in ("ask", "ask_screen") and isinstance(question, str) and question.strip():
            forwarded["question"] = question.strip()[:MAX_QUESTION_CHARS]
        if action == "hide_from_sharing":
            forwarded["hidden"] = hidden
        self._send_to_host(forwarded)

    def chat_from_guest(self, guest: Guest, text: object) -> None:
        """A guest sent a chat message. It reaches everyone even while the host is offline; the
        host is sent it when it comes back."""
        if guest.id not in self.guests:
            return
        now = time.monotonic()
        while guest.chat_times and now - guest.chat_times[0] > CHAT_WINDOW_S:
            guest.chat_times.popleft()
        if len(guest.chat_times) >= CHAT_BURST:
            guest.send(
                {
                    "type": "warning",
                    "code": "chat_too_fast",
                    "message": "too many messages at once; wait a moment",
                }
            )
            return
        if self._post(guest.describe(), text) is not None:
            guest.chat_times.append(now)

    def _post(self, sender: dict, text: object, *, host: bool = False) -> dict | None:
        """Keep a chat message and send it to everyone, its sender included. ``None`` for one
        with no text."""
        if not isinstance(text, str):
            return None
        text = text.strip()[:MAX_CHAT_CHARS]
        if not text:
            return None
        message: dict = {
            "id": uuid.uuid4().hex[:12],
            "at": int(time.time() * 1000),
            "from": sender,
            "text": text,
        }
        if host:
            message["host"] = True
        self._chat.append(message)
        out = {"type": "chat", "message": message}
        self._broadcast(out)
        if self._send_to_host is not None:
            self._send_to_host(out)
        return message

    def snapshot(self, guest: Guest) -> dict:
        return {
            "type": "joined",
            "session_id": self.session_id,
            "you": guest.describe(),
            "host": {"name": self.host_name, "online": self.host_online},
            "state": dict(self.state),
            "finals": list(self._finals),
            "partials": list(self._partials.values()),
            # Newest first, the order the session window lists them in.
            "answers": [
                {**answer, "blocks": [dict(block) for block in answer["blocks"]]}
                for answer in reversed(self._answers.values())
            ],
            # Oldest first, the order the chat lists them in.
            "chat": list(self._chat),
        }

    def describe(self) -> dict:
        return {
            "session_id": self.session_id,
            "host": {"name": self.host_name, "online": self.host_online},
            "guests": len(self.guests),
        }

    def end(self, reason: str) -> None:
        """Close every guest and forget the room."""
        if self.ended:
            return
        self.ended = True
        if self._expiry is not None:
            self._expiry.cancel()
            self._expiry = None
        for guest in list(self.guests.values()):
            guest.close({"type": "session_ended", "reason": reason})
        self.guests.clear()
        self._on_end(self)
        logger.info("session %s: shared session ended (%s)", self.session_id, reason)

    def _broadcast(self, message: dict) -> None:
        for guest in list(self.guests.values()):
            guest.send(message)


class RoomRegistry:
    """Every shared session in this process, by session id."""

    def __init__(self) -> None:
        self._rooms: dict[str, Room] = {}

    def host(
        self,
        session_id: str,
        *,
        owner_id: uuid.UUID,
        host_name: str,
        host_key: object,
        send: Callable[[dict], None],
    ) -> Room | None:
        """Open the room for a host socket, or re-attach it after a reconnect.

        ``None`` when the session id is already shared by a different account: a session id is
        minted by the client, and one account must not be able to take over another's room by
        sending the same one.
        """
        room = self._rooms.get(session_id)
        if room is not None and room.owner_id != owner_id:
            logger.warning(
                "session %s is already shared by another account; not sharing this one",
                session_id,
            )
            return None
        if room is None:
            room = Room(session_id, owner_id, host_name, on_end=self._forget)
            self._rooms[session_id] = room
        room.host_name = host_name
        room.attach(host_key, send)
        return room

    def get(self, session_id: str) -> Room | None:
        return self._rooms.get(session_id)

    def end_all(self, reason: str = "server_stopping") -> None:
        for room in list(self._rooms.values()):
            room.end(reason)

    def _forget(self, room: Room) -> None:
        if self._rooms.get(room.session_id) is room:
            del self._rooms[room.session_id]
