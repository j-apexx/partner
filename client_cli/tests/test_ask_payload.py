"""What the client puts in an ``ask``, and when it stops sending a transcript.

The server half of this contract is tested in `server/tests/test_stream.py`; this is the other
end of it. ``TranscriptionClient`` is built directly rather than run, because `request_ask` is
a synchronous method called from the hotkey and needs nothing but a sink and a connection.
"""

from __future__ import annotations

import asyncio

from config import ClientConfig
from meeting_protocol import SOURCE_MIC, SOURCE_SPEAKER
from stream import ControlItem, FrameSink, TranscriptionClient


class RecordingRenderer:
    """Swallows output and keeps the warnings, which are the only ones asserted on."""

    def __init__(self) -> None:
        self.warnings: list[str] = []

    def __getattr__(self, _name):
        return lambda *args, **kwargs: None

    def warning(self, message: str) -> None:
        self.warnings.append(message)


def make_client() -> TranscriptionClient:
    client = TranscriptionClient(ClientConfig(), RecordingRenderer())
    client._sink = FrameSink(asyncio.get_event_loop(), 64)
    # `request_ask` refuses when there is no connection; any non-None sentinel will do.
    client._connection = object()
    return client


def ready(**overrides) -> dict:
    return {"type": "ready", "session_id": "s", "model": "m", "device": "cpu", **overrides}


def sent_ask(client: TranscriptionClient) -> dict:
    """The one control message `request_ask` pushed."""
    items = [item for item in client._sink._items if isinstance(item, ControlItem)]
    assert len(items) == 1, items
    return items[0].message


async def test_the_transcript_is_sent_when_the_client_owns_it():
    client = make_client()
    client._handle(ready(transcript_owner="client"))
    client.transcript.add_final(SOURCE_SPEAKER, "what is a VPC?")
    client.request_ask()

    payload = sent_ask(client)
    assert payload["type"] == "ask"
    assert payload["transcript"] == "They: what is a VPC?"
    assert payload["system_prompt"]
    assert payload["ask_id"]


async def test_an_older_server_that_says_nothing_still_gets_a_transcript():
    """The field is absent from an older server's `ready`, and the fallback has to be the safe
    direction: dropping the transcript against a server that keeps none refuses every ask."""
    client = make_client()
    client._handle(ready())
    client.transcript.add_final(SOURCE_SPEAKER, "still sent")
    client.request_ask()
    assert sent_ask(client)["transcript"] == "They: still sent"


async def test_the_transcript_is_omitted_when_the_server_owns_it():
    """Twelve kilobytes a keypress, and -- more to the point -- the server's copy survived the
    reconnect this one may not have."""
    client = make_client()
    client._handle(ready(transcript_owner="server"))
    client.transcript.add_final(SOURCE_SPEAKER, "the server has this too")
    client.request_ask()

    payload = sent_ask(client)
    assert "transcript" not in payload
    assert payload["system_prompt"]


async def test_ownership_is_relearned_on_every_ready():
    """A reconnect can land on a differently configured server, or on the same one with its
    store now unreachable."""
    client = make_client()
    client._handle(ready(transcript_owner="server"))
    assert client._server_owns_transcript is True
    client._handle(ready(transcript_owner="client"))
    assert client._server_owns_transcript is False
    client._handle(ready())
    assert client._server_owns_transcript is False


async def test_nothing_said_yet_is_still_refused_locally():
    """The local check stays correct even when the server owns the transcript: `session_id` is
    minted once per *process*, so this buffer is never emptier than the server's. It saves a
    round trip and tells the candidate immediately."""
    client = make_client()
    client._handle(ready(transcript_owner="server"))
    client.request_ask()

    assert not [item for item in client._sink._items if isinstance(item, ControlItem)]
    assert client.renderer.warnings == ["nothing has been transcribed yet"]


async def test_a_live_caption_alone_is_enough_to_ask():
    """At ask time the question often exists only as a partial -- whisper's final is seconds
    behind -- so this must not be treated as an empty transcript."""
    client = make_client()
    client._handle(ready(transcript_owner="client"))
    client.transcript.note_partial(SOURCE_MIC, "so what would you")
    client.request_ask()
    assert sent_ask(client)["transcript"] == "You (still speaking): so what would you"
