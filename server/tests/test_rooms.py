"""Shared sessions: a host streams, guests join by its session id, see what it sees, and act.

The socket tests drive a real host on ``/v1/stream`` and real guests on ``/v1/join``; the unit
tests at the bottom pin the parts of ``Room`` that are about matching the host's screen exactly.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from conftest import (
    FakeAnswerEngine,
    FakeControlStore,
    FakePersistence,
    FakeTranscriber,
    silence,
    speech,
)
from test_stream import make_client, next_of, send_audio

from auth import hash_token
from meeting_protocol import SOURCE_MIC, SOURCE_SPEAKER
from rooms import CHAT_BURST, GUEST_QUEUE_SIZE, MAX_GUESTS, Guest, Room

HOST_TOKEN = "host-token"
GUEST_TOKEN = "guest-token"
SESSION = "shared-session"


def accounts() -> tuple[FakePersistence, object, object]:
    """A control plane with two signed-in accounts: the host (Admin) and a guest (Viewer)."""
    control = FakeControlStore()
    host = control.accounts["admin@example.com"].account
    guest = control.accounts["viewer@example.com"].account
    later = datetime.now(UTC) + timedelta(hours=1)
    control.tokens[hash_token(HOST_TOKEN)] = (host.id, later)
    control.tokens[hash_token(GUEST_TOKEN)] = (guest.id, later)
    return FakePersistence(control=control), host, guest


def host_hello(ws, *, share=True, token=HOST_TOKEN, session_id=SESSION) -> dict:
    ws.send_json(
        {
            "type": "hello",
            "session_id": session_id,
            "sample_rate": 16000,
            "sources": [SOURCE_MIC, SOURCE_SPEAKER],
            "language": "en",
            "token": token,
            **({"share": True} if share else {}),
        }
    )
    message = ws.receive_json()
    while message["type"] == "loading":
        message = ws.receive_json()
    return message


def join(ws, *, token: str | None = GUEST_TOKEN, session_id=SESSION) -> dict:
    ws.send_json(
        {
            "type": "join",
            "session_id": session_id,
            **({"token": token} if token is not None else {}),
        }
    )
    return ws.receive_json()


def guests_of(ws, count: int) -> list[dict]:
    """Read the host's guest lists until one has ``count`` guests. The host is told on connect,
    so the first is often an empty one."""
    for _ in range(20):
        guests = next_of(ws, "guests")["guests"]
        if len(guests) == count:
            return guests
    raise AssertionError(f"never saw {count} guests")


def host_ask(ws, ask_id="a1", **extra) -> None:
    ws.send_json(
        {
            "type": "ask",
            "ask_id": ask_id,
            "system_prompt": "notes",
            "transcript": "They: tell me about VPCs",
            **extra,
        }
    )


# ---------------------------------------------------------------- joining


def test_a_guest_joins_and_the_host_is_told_who():
    persistence, host, guest = accounts()
    with make_client(persistence=persistence) as client:
        with client.websocket_connect("/v1/stream") as host_ws:
            ready = host_hello(host_ws)
            assert ready["share"] is True
            with client.websocket_connect("/v1/join") as guest_ws:
                joined = join(guest_ws)
                assert joined["type"] == "joined"
                assert joined["session_id"] == SESSION
                assert joined["host"] == {"name": host.name, "online": True}
                assert joined["you"]["name"] == guest.name
                assert joined["answers"] == [] and joined["finals"] == []
                assert guests_of(host_ws, 1) == [joined["you"]]
            # And told again when it leaves.
            assert guests_of(host_ws, 0) == []


def test_a_session_is_shared_only_when_its_client_asks():
    persistence, _, _ = accounts()
    with make_client(persistence=persistence) as client:
        with client.websocket_connect("/v1/stream") as host_ws:
            assert "share" not in host_hello(host_ws, share=False)
            with client.websocket_connect("/v1/join") as guest_ws:
                refused = join(guest_ws)
                assert refused == {
                    "type": "error",
                    "code": "unknown_session",
                    "message": "no live session with that id",
                }


def test_a_session_without_an_account_is_never_shared():
    persistence, _, _ = accounts()
    with make_client(persistence=persistence) as client:
        with client.websocket_connect("/v1/stream") as host_ws:
            host_ws.send_json(
                {"type": "hello", "session_id": SESSION, "sample_rate": 16000, "share": True}
            )
            assert "share" not in next_of(host_ws, "ready")


@pytest.mark.parametrize("token", [None, "not-a-token"])
def test_joining_needs_an_account(token):
    persistence, _, _ = accounts()
    with make_client(persistence=persistence) as client:
        with client.websocket_connect("/v1/stream") as host_ws:
            host_hello(host_ws)
            with client.websocket_connect("/v1/join") as guest_ws:
                assert join(guest_ws, token=token)["code"] == "sign_in_required"


def test_the_first_frame_must_be_a_join():
    persistence, _, _ = accounts()
    with make_client(persistence=persistence) as client, client.websocket_connect("/v1/join") as ws:
        ws.send_json({"type": "hello"})
        assert ws.receive_json()["code"] == "bad_hello"


def test_a_room_can_be_looked_up_before_joining():
    persistence, host, _ = accounts()
    with make_client(persistence=persistence) as client:
        auth = {"authorization": f"Bearer {GUEST_TOKEN}"}
        assert client.get(f"/v1/rooms/{SESSION}", headers=auth).status_code == 404
        with client.websocket_connect("/v1/stream") as host_ws:
            host_hello(host_ws)
            body = client.get(f"/v1/rooms/{SESSION}", headers=auth).json()
            assert body == {
                "session_id": SESSION,
                "host": {"name": host.name, "online": True},
                "guests": 0,
            }
            assert client.get(f"/v1/rooms/{SESSION}").status_code == 401


def test_another_account_cannot_take_over_a_shared_session():
    persistence, _, _ = accounts()
    with make_client(persistence=persistence) as client:
        with client.websocket_connect("/v1/stream") as host_ws:
            host_hello(host_ws)
            with client.websocket_connect("/v1/stream") as other:
                # Same session id, different account: transcribed, but not shared.
                assert "share" not in host_hello(other, token=GUEST_TOKEN)
            with client.websocket_connect("/v1/join") as guest_ws:
                assert join(guest_ws)["host"]["online"] is True


# ---------------------------------------------------------------- what a guest sees


def test_a_guest_sees_the_hosts_captions_and_answers():
    persistence, _, _ = accounts()
    engine = FakeAnswerEngine(["Hub ", "and spoke."])
    with make_client(
        FakeTranscriber(texts=["how would you lay out VPCs"]),
        answer_engine=engine,
        persistence=persistence,
    ) as client:
        with client.websocket_connect("/v1/stream") as host_ws:
            host_hello(host_ws)
            with client.websocket_connect("/v1/join") as guest_ws:
                join(guest_ws)
                send_audio(host_ws, SOURCE_SPEAKER, silence(100) + speech(600) + silence(500))
                final = next_of(guest_ws, "final")
                assert (final["source"], final["text"], final["n"]) == (
                    SOURCE_SPEAKER,
                    "how would you lay out VPCs",
                    1,
                )
                host_ask(host_ws, question="and egress?")
                opened = next_of(guest_ws, "answer_open")
                assert opened["ask_id"] == "a1"
                assert opened["question"] == "and egress?"
                assert "asked_by" not in opened
                text = ""
                while (message := next_of(guest_ws, "answer_delta", "answer_end"))[
                    "type"
                ] == "answer_delta":
                    text += message["text"]
                assert text == "Hub and spoke."
                assert message["reason"] == "stop"


def test_a_late_joiner_is_shown_the_session_so_far():
    persistence, _, _ = accounts()
    with make_client(
        FakeTranscriber(texts=["tell me about yourself"]),
        answer_engine=FakeAnswerEngine(["I build ", "networks."]),
        persistence=persistence,
    ) as client:
        with client.websocket_connect("/v1/stream") as host_ws:
            host_hello(host_ws)
            send_audio(host_ws, SOURCE_SPEAKER, silence(100) + speech(600) + silence(500))
            next_of(host_ws, "final")
            host_ask(host_ws)
            next_of(host_ws, "answer_end")
            host_ws.send_json({"type": "share_state", "state": {"font_size": 18, "captures": 2}})
            with client.websocket_connect("/v1/join") as guest_ws:
                joined = join(guest_ws)
    assert [line["text"] for line in joined["finals"]] == ["tell me about yourself"]
    assert joined["state"] == {"font_size": 18, "captures": 2}
    [answer] = joined["answers"]
    assert answer["ask_id"] == "a1"
    assert answer["status"] == "done" and answer["reason"] == "stop"
    assert "".join(block["text"] for block in answer["blocks"]) == "I build networks."


def test_the_hosts_display_state_reaches_its_guests():
    persistence, _, _ = accounts()
    with make_client(persistence=persistence) as client:
        with client.websocket_connect("/v1/stream") as host_ws:
            host_hello(host_ws)
            with client.websocket_connect("/v1/join") as guest_ws:
                join(guest_ws)
                host_ws.send_json(
                    {"type": "share_state", "state": {"font_size": 20, "captures": 1, "x": 3}}
                )
                assert next_of(guest_ws, "host_state")["state"] == {"font_size": 20, "captures": 1}


# ---------------------------------------------------------------- what a guest does


def test_a_guest_action_is_handed_to_the_host():
    persistence, _, guest = accounts()
    with make_client(persistence=persistence) as client:
        with client.websocket_connect("/v1/stream") as host_ws:
            host_hello(host_ws)
            with client.websocket_connect("/v1/join") as guest_ws:
                me = join(guest_ws)["you"]
                guest_ws.send_json({"type": "action", "action": "ask", "question": " why us? "})
                action = next_of(host_ws, "guest_action")
                assert action == {
                    "type": "guest_action",
                    "action": "ask",
                    "guest": {"id": me["id"], "name": guest.name},
                    "question": "why us?",
                }
                guest_ws.send_json({"type": "action", "action": "font_larger"})
                assert next_of(host_ws, "guest_action")["action"] == "font_larger"


def test_a_guest_can_hide_the_hosts_windows_from_screen_sharing():
    persistence, _, _ = accounts()
    with make_client(persistence=persistence) as client:
        with client.websocket_connect("/v1/stream") as host_ws:
            host_hello(host_ws)
            with client.websocket_connect("/v1/join") as guest_ws:
                join(guest_ws)
                guest_ws.send_json(
                    {"type": "action", "action": "hide_from_sharing", "hidden": True}
                )
                action = next_of(host_ws, "guest_action")
                assert (action["action"], action["hidden"]) == ("hide_from_sharing", True)
                # The host does it and says so; the guest's button follows.
                host_ws.send_json(
                    {"type": "share_state", "state": {"font_size": 15, "hidden_from_sharing": True}}
                )
                assert next_of(guest_ws, "host_state")["state"] == {
                    "font_size": 15,
                    "hidden_from_sharing": True,
                }
                # A bare toggle is refused: the value has to be said.
                guest_ws.send_json({"type": "action", "action": "hide_from_sharing"})
                assert next_of(guest_ws, "warning")["code"] == "bad_action"


def test_an_unknown_action_is_refused_to_the_guest():
    persistence, _, _ = accounts()
    with make_client(persistence=persistence) as client:
        with client.websocket_connect("/v1/stream") as host_ws:
            host_hello(host_ws)
            with client.websocket_connect("/v1/join") as guest_ws:
                join(guest_ws)
                guest_ws.send_json({"type": "action", "action": "end_session"})
                assert next_of(guest_ws, "warning")["code"] == "bad_action"


def test_an_ask_for_a_guest_says_who_asked():
    persistence, _, guest = accounts()
    with make_client(answer_engine=FakeAnswerEngine(["ok"]), persistence=persistence) as client:
        with client.websocket_connect("/v1/stream") as host_ws:
            host_hello(host_ws)
            with client.websocket_connect("/v1/join") as guest_ws:
                me = join(guest_ws)["you"]
                host_ask(host_ws, asked_by=me["id"])
                assert next_of(guest_ws, "answer_open")["asked_by"] == {
                    "id": me["id"],
                    "name": guest.name,
                }


# ---------------------------------------------------------------- the host coming and going


def test_a_host_that_says_goodbye_ends_the_session_for_its_guests():
    persistence, _, _ = accounts()
    with make_client(persistence=persistence) as client:
        with client.websocket_connect("/v1/join") as guest_ws:
            with client.websocket_connect("/v1/stream") as host_ws:
                host_hello(host_ws)
                # Joined from inside, so the room exists; read on after the host goes.
                with client.websocket_connect("/v1/join") as inner:
                    join(inner)
                    host_ws.send_json({"type": "bye"})
                    assert next_of(inner, "session_ended")["reason"] == "ended"
            assert join(guest_ws)["code"] == "unknown_session"
        assert client.app.state.rooms.get(SESSION) is None


def test_a_host_that_drops_is_waited_for():
    persistence, _, _ = accounts()
    with make_client(persistence=persistence) as client:
        host_ws = client.websocket_connect("/v1/stream").__enter__()
        host_hello(host_ws)
        with client.websocket_connect("/v1/join") as guest_ws:
            join(guest_ws)
            host_ws.__exit__(None, None, None)
            assert next_of(guest_ws, "host") == {"type": "host", "online": False}
            guest_ws.send_json({"type": "action", "action": "ask"})
            assert next_of(guest_ws, "warning")["code"] == "host_offline"
            with client.websocket_connect("/v1/stream") as again:
                assert host_hello(again)["share"] is True
                assert next_of(guest_ws, "host") == {"type": "host", "online": True}
                # And the host hears who is still here.
                assert len(guests_of(again, 1)) == 1


def test_a_full_session_refuses_one_more():
    persistence, _, _ = accounts()
    with make_client(persistence=persistence) as client:
        with client.websocket_connect("/v1/stream") as host_ws:
            host_hello(host_ws)
            room = client.app.state.rooms.get(SESSION)
            for _ in range(MAX_GUESTS):
                room.join(uuid.uuid4(), "someone")
            with client.websocket_connect("/v1/join") as guest_ws:
                assert join(guest_ws)["code"] == "room_full"


# ---------------------------------------------------------------- chat


def test_the_host_and_its_guests_chat():
    persistence, host, guest = accounts()
    with make_client(persistence=persistence) as client:
        with client.websocket_connect("/v1/stream") as host_ws:
            host_hello(host_ws)
            with client.websocket_connect("/v1/join") as guest_ws:
                me = join(guest_ws)["you"]
                guest_ws.send_json({"type": "chat", "text": "  mention the migration  "})
                # Everyone gets it from the server, the sender included, so all agree on it.
                to_host = next_of(host_ws, "chat")["message"]
                assert next_of(guest_ws, "chat")["message"] == to_host
                assert to_host["from"] == {"id": me["id"], "name": guest.name}
                assert to_host["text"] == "mention the migration"
                assert "host" not in to_host

                host_ws.send_json({"type": "chat", "text": "on it"})
                reply = next_of(guest_ws, "chat")["message"]
                assert reply["from"] == {"id": "host", "name": host.name}
                assert reply["host"] is True
                assert next_of(host_ws, "chat")["message"] == reply

                # A blank one is dropped; the next one still arrives.
                guest_ws.send_json({"type": "chat", "text": "   "})
                guest_ws.send_json({"type": "chat", "text": "thanks"})
                assert next_of(host_ws, "chat")["message"]["text"] == "thanks"


def test_a_late_joiner_is_shown_the_chat_so_far():
    persistence, _, _ = accounts()
    with make_client(persistence=persistence) as client:
        with client.websocket_connect("/v1/stream") as host_ws:
            host_hello(host_ws)
            host_ws.send_json({"type": "chat", "text": "first"})
            host_ws.send_json({"type": "chat", "text": "second"})
            # Sent to the host too, which is how it knows the room has them.
            next_of(host_ws, "chat")
            next_of(host_ws, "chat")
            with client.websocket_connect("/v1/join") as guest_ws:
                chat = join(guest_ws)["chat"]
                assert [message["text"] for message in chat] == ["first", "second"]


def test_a_host_that_comes_back_is_sent_what_it_missed():
    persistence, _, _ = accounts()
    with make_client(persistence=persistence) as client:
        host_ws = client.websocket_connect("/v1/stream").__enter__()
        host_hello(host_ws)
        with client.websocket_connect("/v1/join") as guest_ws:
            join(guest_ws)
            host_ws.__exit__(None, None, None)
            next_of(guest_ws, "host")
            # Chat carries on without the host.
            guest_ws.send_json({"type": "chat", "text": "are you back?"})
            assert next_of(guest_ws, "chat")["message"]["text"] == "are you back?"
            with client.websocket_connect("/v1/stream") as again:
                host_hello(again)
                history = next_of(again, "chat_history")["messages"]
                assert [message["text"] for message in history] == ["are you back?"]


def test_an_unshared_session_ignores_chat():
    persistence, _, _ = accounts()
    with make_client(persistence=persistence) as client:
        with client.websocket_connect("/v1/stream") as host_ws:
            host_hello(host_ws, share=False)
            host_ws.send_json({"type": "chat", "text": "hello?"})
            host_ws.send_json({"type": "nonsense"})
            # Not an unknown message, and nothing is sent back: the first warning is the next one.
            warning = next_of(host_ws, "warning", "chat")
            assert warning["type"] == "warning" and "nonsense" in warning["message"]
            assert client.app.state.rooms.get(SESSION) is None


# ---------------------------------------------------------------- Room, directly


def room_with_guest() -> tuple[Room, object, list[dict], Guest]:
    sent_to_host: list[dict] = []
    room = Room("s", uuid.uuid4(), "Host", on_end=lambda _room: None)
    host = object()
    room.attach(host, sent_to_host.append)
    guest = room.join(uuid.uuid4(), "Guest")
    guest.queue.get_nowait()  # the snapshot
    return room, host, sent_to_host, guest


def drain(guest) -> list[dict]:
    out = []
    while not guest.queue.empty():
        out.append(guest.queue.get_nowait())
    return out


def test_only_the_newest_asks_deltas_are_shown_as_on_the_host():
    room, host, _, guest = room_with_guest()
    room.on_host_ask(host, {"ask_id": "old"})
    room.on_host_ask(host, {"ask_id": "new"})
    room.from_host(host, {"type": "answer_delta", "ask_id": "old", "text": "stale"})
    room.from_host(host, {"type": "answer_end", "ask_id": "old", "reason": "superseded"})
    room.from_host(
        host, {"type": "answer_delta", "ask_id": "new", "text": "fresh", "stage": "quick"}
    )
    sent = [m for m in drain(guest) if m["type"] != "answer_open"]
    assert sent == [{"type": "answer_delta", "ask_id": "new", "text": "fresh", "stage": "quick"}]


def test_a_dropped_host_closes_its_pending_answer():
    async def run():
        room, host, _, guest = room_with_guest()
        room.on_host_ask(host, {"ask_id": "a"})
        room.detach(host, said_bye=False)
        sent = drain(guest)
        assert {"type": "answer_end", "ask_id": "a", "reason": "disconnected"} in sent
        assert sent[-1] == {"type": "host", "online": False}
        room.end("test")

    asyncio.run(run())


def test_a_guest_that_falls_behind_is_let_go():
    room, host, _, guest = room_with_guest()
    for _ in range(GUEST_QUEUE_SIZE + 5):
        room.from_host(host, {"type": "partial", "source": 1, "text": "x", "start": 0, "end": 1})
    assert guest.closed
    sent = drain(guest)
    assert sent[-2]["code"] == "too_slow" and sent[-1] is None


def test_a_final_settles_the_live_caption_in_the_snapshot():
    room, host, _, guest = room_with_guest()
    room.from_host(
        host, {"type": "partial", "source": 1, "text": "how wo", "start": 2.0, "end": 2.5}
    )
    assert room.snapshot(guest)["partials"][0]["text"] == "how wo"
    room.from_host(
        host, {"type": "final", "source": 1, "text": "how would", "start": 2.0, "end": 3.0}
    )
    snapshot = room.snapshot(guest)
    assert snapshot["partials"] == []
    assert snapshot["finals"][0]["n"] == 1


def test_chat_is_cut_to_length_and_kept_for_the_snapshot():
    room, host, sent_to_host, guest = room_with_guest()
    room.chat_from_guest(guest, "x" * 5000)
    room.chat_from_guest(guest, 42)
    message = drain(guest)[0]["message"]
    assert len(message["text"]) == 1000
    assert sent_to_host[-1] == {"type": "chat", "message": message}
    assert room.snapshot(guest)["chat"] == [message]


def test_a_guest_that_floods_the_chat_is_slowed_down():
    room, host, sent_to_host, guest = room_with_guest()
    for index in range(CHAT_BURST + 3):
        room.chat_from_guest(guest, f"message {index}")
    sent = drain(guest)
    assert sum(1 for m in sent if m["type"] == "chat") == CHAT_BURST
    assert sent[-1]["code"] == "chat_too_fast"
    assert sum(1 for m in sent_to_host if m["type"] == "chat") == CHAT_BURST
    # The host is not limited: it can only crowd out its own captions.
    for _ in range(CHAT_BURST + 3):
        room.chat_from_host(host, "go on")
    assert sum(1 for m in drain(guest) if m["type"] == "chat") == CHAT_BURST + 3


def test_a_guest_that_has_left_cannot_chat():
    room, host, sent_to_host, guest = room_with_guest()
    room.leave(guest)
    room.chat_from_guest(guest, "still here?")
    assert room.snapshot(guest)["chat"] == []
